# Baseline PyTorch LLaVA-1.5-7B for Triton Python backend (decoupled streaming).
# Matches tensor names expected by benchmark/bench_triton_vlm.py (aligned with vLLM backend).

from __future__ import annotations

import base64
import json
import os
import threading
import traceback
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import triton_python_backend_utils as pb_utils
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration, TextIteratorStreamer


def _get_input_tensor(request, name: str):
    try:
        return pb_utils.get_input_tensor_by_name(request, name)
    except Exception:
        return None


def _parse_request(request) -> Tuple[Any, bool, Dict[str, Any], bool, bool]:
    """Returns (prompt_or_dict, stream, sampling_dict, exclude_in_out, want_tok)."""
    text_t = _get_input_tensor(request, "text_input")
    assert text_t is not None
    prompt = text_t.as_numpy()[0]
    if isinstance(prompt, bytes):
        prompt = prompt.decode("utf-8")

    images_vllm: List[Any] = []
    img_t = _get_input_tensor(request, "image")
    if img_t is not None:
        for row in img_t.as_numpy().flatten():
            s = row.decode("utf-8") if isinstance(row, bytes) else str(row)
            raw = base64.b64decode(s)
            images_vllm.append(Image.open(BytesIO(raw)).convert("RGB"))

    stream_t = _get_input_tensor(request, "stream")
    stream = bool(stream_t.as_numpy()[0]) if stream_t is not None else False

    excl_t = _get_input_tensor(request, "exclude_input_in_output")
    exclude_in_out = True
    if excl_t is not None:
        exclude_in_out = bool(excl_t.as_numpy()[0])

    samp_t = _get_input_tensor(request, "sampling_parameters")
    if samp_t is not None:
        sampling = json.loads(samp_t.as_numpy()[0].decode("utf-8"))
    else:
        sampling = {}

    want_tok = _get_input_tensor(request, "return_num_output_tokens")
    want_tok_b = bool(want_tok.as_numpy()[0]) if want_tok is not None else False

    if images_vllm:
        prompt_payload: Any = {
            "prompt": prompt,
            "multi_modal_data": {"image": images_vllm},
        }
    else:
        prompt_payload = prompt

    return prompt_payload, stream, sampling, exclude_in_out, want_tok_b


class TritonPythonModel:
    def _send_text_chunk(
        self,
        sender: Any,
        chunk: str,
        want_tok: bool,
        *,
        final: bool,
    ) -> None:
        delta_ids = self.processor.tokenizer.encode(
            chunk, add_special_tokens=False
        )
        n_delta = max(1, len(delta_ids))
        outs: List[pb_utils.Tensor] = [
            pb_utils.Tensor(
                "text_output",
                np.asarray([chunk.encode("utf-8")], dtype=np.object_),
            )
        ]
        if want_tok:
            outs.append(
                pb_utils.Tensor(
                    "num_output_tokens",
                    np.asarray([n_delta], dtype=np.uint32),
                )
            )
        flags = (
            pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL
            if final
            else 0
        )
        sender.send(pb_utils.InferenceResponse(output_tensors=outs), flags=flags)

    def initialize(self, args: Dict[str, Any]) -> None:
        self.logger = pb_utils.Logger
        model_id = os.environ.get("HF_MODEL_ID", "llava-hf/llava-1.5-7b-hf")
        dtype = torch.float16
        self.device = torch.device("cuda:0")
        self.processor = AutoProcessor.from_pretrained(
            model_id, trust_remote_code=True
        )
        self.model = LlavaForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map={"": 0},
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        self.model_id = model_id

    def execute(self, requests: List[Any]) -> None:
        for request in requests:
            threading.Thread(target=self._handle, args=(request,), daemon=True).start()
        return None

    def _build_inputs(self, prompt_obj: Any) -> Dict[str, torch.Tensor]:
        if isinstance(prompt_obj, dict):
            text = prompt_obj["prompt"]
            imgs = prompt_obj["multi_modal_data"]["image"]
            if not isinstance(imgs, list):
                imgs = [imgs]
            inputs = self.processor(
                text=text, images=imgs[0] if len(imgs) == 1 else imgs, return_tensors="pt"
            )
        else:
            inputs = self.processor(text=prompt_obj, return_tensors="pt")
        return inputs.to(self.device, torch.float16)

    def _handle(self, request: Any) -> None:
        sender = request.get_response_sender()
        try:
            prompt_obj, stream, sampling, _exclude_in_out, want_tok = _parse_request(
                request
            )
            max_new = int(sampling.get("max_tokens", "64"))
            temperature = float(sampling.get("temperature", "0.0"))
            inputs = self._build_inputs(prompt_obj)

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new,
                "do_sample": temperature > 0.0,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature

            if not stream:
                with torch.inference_mode():
                    out_ids = self.model.generate(**inputs, **gen_kwargs)
                text = self.processor.batch_decode(
                    out_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )[0]
                out_tensors = [
                    pb_utils.Tensor(
                        "text_output",
                        np.asarray([text.encode("utf-8")], dtype=np.object_),
                    )
                ]
                if want_tok:
                    n = int(out_ids.shape[1] - inputs["input_ids"].shape[1])
                    out_tensors.append(
                        pb_utils.Tensor(
                            "num_output_tokens",
                            np.asarray([max(1, n)], dtype=np.uint32),
                        )
                    )
                sender.send(
                    pb_utils.InferenceResponse(output_tensors=out_tensors),
                    flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL,
                )
                return

            streamer = TextIteratorStreamer(
                self.processor.tokenizer, skip_prompt=True, skip_special_tokens=True
            )

            def _run_gen() -> None:
                with torch.inference_mode():
                    self.model.generate(**inputs, streamer=streamer, **gen_kwargs)

            th = threading.Thread(target=_run_gen, daemon=True)
            th.start()

            prev_text = ""
            pending: Optional[str] = None
            for new_text in streamer:
                chunk = new_text[len(prev_text) :]
                prev_text = new_text
                if not chunk:
                    continue
                if pending is not None:
                    self._send_text_chunk(
                        sender, pending, want_tok, final=False
                    )
                pending = chunk

            if pending is not None:
                self._send_text_chunk(sender, pending, want_tok, final=True)

            th.join(timeout=600.0)
        except Exception:
            msg = traceback.format_exc()
            self.logger.log_error(msg)
            err = pb_utils.TritonError(f"pytorch_llava: {msg}")
            sender.send(
                pb_utils.InferenceResponse(
                    output_tensors=[
                        pb_utils.Tensor(
                            "text_output",
                            np.asarray([b"error"], dtype=np.object_),
                        )
                    ],
                    error=err,
                ),
                flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL,
            )

    def finalize(self) -> None:
        pass

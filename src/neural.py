import math
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

NAT_TO_BITS = -1.0 / math.log(2.0)

# mgpt gets much worse after about 512 tokens, so it only ever sees this many at once
WINDOW = {"ai-forever/mGPT": 512}


class NeuralSurprisalScorer:
    def __init__(self, model_name: str, device: str = "mps", dtype=torch.float16):
        self.model_name = model_name
        self.device = device
        print(f"Loading tokenizer & model: {model_name} on {device} ({dtype})...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            device_map=device,
        )
        self.model.eval()

    @torch.no_grad()
    def score_text(self, text: str) -> tuple[list[str], list[float]]:
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=True,
        )
        input_ids = enc["input_ids"].to(self.device)
        logits = self.model(input_ids).logits[0]

        log_probs = F.log_softmax(logits[:-1].float(), dim=-1)
        target_ids = input_ids[0, 1:]

        token_nats = (
            log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1).cpu().tolist()
        )
        token_bits = [lp * NAT_TO_BITS for lp in token_nats]
        tokens = self.tokenizer.convert_ids_to_tokens(target_ids.cpu().tolist())
        return tokens, token_bits

    @torch.no_grad()
    def score_continuation(
        self, prompt: str, cont: str, max_length: int = 2048, max_prompt: int = 512
    ) -> tuple[list[str], list[float]]:
        """Scores continuation tokens conditioned on the prompt prefix.

        BLOOM and mGPT both have a 2048-token context, so the continuation is kept
        whole and the neural scores cover the same text as the Kneser-Ney scores.
        If the prompt is too long, its start is dropped, keeping the words right
        before the continuation.
        """
        prompt_ids = self.tokenizer(prompt, add_special_tokens=True)["input_ids"]
        prompt_ids = prompt_ids[-max_prompt:]
        cont_ids = self.tokenizer(" " + cont.lstrip(), add_special_tokens=False)[
            "input_ids"
        ]
        window = WINDOW.get(self.model_name)
        if window is not None:
            bits = self.score_in_windows(prompt_ids, cont_ids, window)
            return self.tokenizer.convert_ids_to_tokens(cont_ids), bits

        cont_ids = cont_ids[: max_length - len(prompt_ids)]

        if not cont_ids:
            return [], []

        full_ids = torch.tensor([prompt_ids + cont_ids], device=self.device)
        logits = self.model(full_ids).logits[0]

        start_idx = len(prompt_ids) - 1
        end_idx = len(prompt_ids) + len(cont_ids) - 1

        cont_logits = logits[start_idx:end_idx].float()
        log_probs = F.log_softmax(cont_logits, dim=-1)
        target_tensor = torch.tensor(cont_ids, device=self.device)

        token_nats = (
            log_probs.gather(-1, target_tensor.unsqueeze(-1)).squeeze(-1).cpu().tolist()
        )
        token_bits = [lp * NAT_TO_BITS for lp in token_nats]
        tokens = self.tokenizer.convert_ids_to_tokens(cont_ids)
        return tokens, token_bits

    @torch.no_grad()
    def score_in_windows(self, prompt_ids, cont_ids, window):
        # scores the continuation half a window at a time. each piece is fed together with
        # the tokens just before it, so every token sees at least half a window of context
        # and the model never sees more than `window` tokens.
        ids = prompt_ids + cont_ids
        step = window // 2
        bits = []
        for start in range(len(prompt_ids), len(ids), step):
            end = min(start + step, len(ids))
            first = max(0, end - window)
            logits = self.model(torch.tensor([ids[first:end]], device=self.device)).logits[0]
            log_probs = F.log_softmax(logits[start - first - 1 : end - first - 1].float(), dim=-1)
            target = torch.tensor(ids[start:end], device=self.device)
            nats = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1).cpu().tolist()
            bits += [n * NAT_TO_BITS for n in nats]
        return bits


if __name__ == "__main__":
    scorer = NeuralSurprisalScorer("bigscience/bloom-3b")
    tokens, bits = scorer.score_continuation(
        "The scientific method relies on",
        "empirical observation and hypothesis testing.",
    )
    for t, b in zip(tokens, bits):
        print(f"{t}\t{b:.4f}")

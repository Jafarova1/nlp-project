"""Model interface: next-token probability over the answer letters A-D."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import LETTERS


class LetterScorer:
    def __init__(self, name: str, chat: bool, device: str = None):
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(self.device).eval()
        self.chat = chat and getattr(self.tok, "chat_template", None) is not None
        ids = [self.tok.encode(l, add_special_tokens=False) for l in LETTERS]
        assert all(len(x) == 1 for x in ids), "letters must be single tokens"
        self.ids = torch.tensor([x[0] for x in ids], device=self.device)

    def format(self, user_text: str) -> str:
        """Same content for all models; instruct models get their chat template."""
        if self.chat:
            t = self.tok.apply_chat_template([{"role": "user", "content": user_text}],
                                             tokenize=False, add_generation_prompt=True)
            return t + "The answer is ("
        return user_text + "\nAnswer: ("

    @torch.no_grad()
    def score(self, texts, batch_size=16):
        """Returns (probs [N,4] renormalised over letters, letter_mass [N], top1_is_letter [N])."""
        P, M, T = [], [], []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.device)
            logits = self.model(**enc).logits[:, -1, :].float()
            full = logits.softmax(-1)
            P.append(logits[:, self.ids].softmax(-1).cpu())
            M.append(full[:, self.ids].sum(-1).cpu())
            T.append((full.argmax(-1, keepdim=True) == self.ids).any(-1).cpu())
        return torch.cat(P).numpy(), torch.cat(M).numpy(), torch.cat(T).numpy()

    @torch.no_grad()
    def generate(self, text: str, max_new_tokens: int = 25) -> str:
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

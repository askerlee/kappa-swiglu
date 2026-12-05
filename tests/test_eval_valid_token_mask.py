import torch

from nanochat.core_eval import evaluate_example_details
from scripts.chat_eval import run_categorical_eval


class _DummyCategoricalTask:
    eval_type = "categorical"

    def __init__(self, items):
        self._items = items

    def __len__(self):
        return len(self._items)

    def __getitem__(self, idx):
        return self._items[idx]

    def evaluate(self, conversation, predicted_letter):
        return predicted_letter == conversation["gold"]


class _DummyCategoricalTokenizer:
    def get_bos_token_id(self):
        return 0

    def render_for_completion(self, conversation):
        return conversation["prompt_ids"]

    def encode(self, letter):
        return [{"A": 1, "B": 2}[letter]]


class _RecordingCategoricalModel:
    def __init__(self):
        self.calls = []

    def get_device(self):
        return torch.device("cpu")

    def __call__(self, prompt_ids, valid_token_mask=None):
        self.calls.append((prompt_ids.clone(), None if valid_token_mask is None else valid_token_mask.clone()))
        bsz, seq_len = prompt_ids.shape
        logits = torch.zeros((bsz, seq_len, 4), dtype=torch.float32)
        # Predict "A" (token 1) at the last valid token of row 0, "B" (token 2) at row 1.
        logits[0, 2, 1] = 10.0
        logits[1, 4, 2] = 10.0
        return logits


def test_run_categorical_eval_passes_valid_token_mask():
    task = _DummyCategoricalTask([
        {"prompt_ids": [0, 5, 6], "letters": ["A", "B"], "gold": "A"},
        {"prompt_ids": [0, 7, 8, 9, 10], "letters": ["A", "B"], "gold": "B"},
    ])
    model = _RecordingCategoricalModel()
    acc = run_categorical_eval(task, _DummyCategoricalTokenizer(), model, batch_size=2)

    assert acc == 1.0
    assert len(model.calls) == 1
    prompt_ids, valid_token_mask = model.calls[0]
    assert prompt_ids.tolist() == [[0, 5, 6, 0, 0], [0, 7, 8, 9, 10]]
    assert valid_token_mask is not None
    assert valid_token_mask.dtype == torch.bool
    assert valid_token_mask.tolist() == [
        [True, True, True, False, False],
        [True, True, True, True, True],
    ]


class _DummyCoreTokenizer:
    def get_bos_token_id(self):
        return 0

    def __call__(self, prompts, prepend=None, num_threads=None):
        prefix = [prepend] if prepend is not None else []
        return [prefix + [ord(ch) % 16 + 1 for ch in p] for p in prompts]


class _RecordingCoreModel:
    def __init__(self):
        self.calls = []

    def __call__(self, input_ids, valid_token_mask=None):
        self.calls.append((input_ids.clone(), None if valid_token_mask is None else valid_token_mask.clone()))
        bsz, seq_len = input_ids.shape
        return torch.zeros((bsz, seq_len, 20), dtype=torch.float32)


def test_core_eval_passes_valid_token_mask_for_padded_batch():
    data = [{"query": "Q?", "choices": ["ab", "cdef"], "gold": 0}]
    task_meta = {
        "task_type": "multiple_choice",
        "num_fewshot": 0,
        "continuation_delimiter": " ",
    }
    model = _RecordingCoreModel()
    evaluate_example_details(0, model, _DummyCoreTokenizer(), data, torch.device("cpu"), task_meta)

    assert len(model.calls) == 1
    input_ids, valid_token_mask = model.calls[0]
    assert valid_token_mask is not None
    assert valid_token_mask.dtype == torch.bool
    # Row 0 ("Q? ab") is 2 chars shorter than Row 1 ("Q? cdef").
    assert valid_token_mask.shape == input_ids.shape
    assert valid_token_mask[0].sum().item() + 2 == valid_token_mask[1].sum().item()
    assert valid_token_mask[0, -2:].tolist() == [False, False]
    assert valid_token_mask[1].all().item()

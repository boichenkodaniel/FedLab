import pytest
import torch
from pydantic import ValidationError

from shared.protocol import TensorPayload, decode_state, encode_state


def test_tensor_state_safe_roundtrip():
    original = {"layer.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]])}
    restored = decode_state(encode_state(original))
    assert torch.equal(original["layer.weight"], restored["layer.weight"])


@pytest.mark.parametrize("shape,values", [([2], [1.0]), ([1], [float("inf")]), ([-2, -3], [1.0] * 6)])
def test_tensor_payload_rejects_bad_shape_or_nonfinite_values(shape, values):
    with pytest.raises(ValidationError):
        TensorPayload(shape=shape, dtype="float32", values=values)

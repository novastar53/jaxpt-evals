import json
import math

import jax.numpy as jnp
import numpy as np
import pytest

from jaxpt_evals.cli import main
from jaxpt_evals.engine import Model, Request, Scorer
from jaxpt_evals.tasks import Question, multiple_choice, perplexity, read_tokens


def bigram():
    return Model(lambda w, ids: w[ids], jnp.array([[0.0, 1.0], [2.0, 0.0]]), 300, 2)


def test_mask_buckets_padding_and_order():
    scorer = Scorer(bigram(), 2)
    rows = [Request([1, 1, 0], 2), Request([0] * 34, 1), Request([0, 1, 0], 1)]
    scores = scorer.score(rows)
    np.testing.assert_allclose(
        scores,
        [
            -np.logaddexp(0, -2),
            -33 * np.logaddexp(0, 1),
            -np.logaddexp(0, -1) - np.logaddexp(0, -2),
        ],
        atol=1e-5,
    )
    assert scorer.targets == 36
    assert scorer.batches == 2
    assert scorer.input_slots == 192
    np.testing.assert_allclose(scores, Scorer(bigram(), 1).score(rows))


def test_prefix_mode_never_sees_answer_or_padding():
    def noncausal(_, x):
        z = jnp.broadcast_to(x.sum(axis=1, keepdims=True) + x.shape[1], x.shape)
        return jnp.stack([z, -z], axis=-1)

    m = Model(noncausal, None, 10, 2, prefix_only=True)
    result = Scorer(m, 3).score([Request([0, 1, 1], 1)])
    assert result[0] == pytest.approx(-np.logaddexp(0, 2) - np.logaddexp(0, 6))


@pytest.mark.parametrize(
    "rows",
    [
        [Request([1, 0] * 140, 12), Request([0, 1] * 70, 64)],
        [Request([1, 0] * 48, 64), Request([0, 1] * 38, 73)],
        [Request([0, 1] * 33, 65)],
    ],
)
def test_chunked_projection_softcap(rows):
    m = bigram()
    m.softcap = 0.5

    expected = Scorer(m, 3).score(rows)
    m.deferred_projection = True
    m.forward = lambda state, ids: (state[ids], lambda x: x)
    np.testing.assert_allclose(Scorer(m, 3).score(rows), expected, atol=1e-4)


@pytest.mark.parametrize(
    "req",
    [
        Request([0, 1], 0),
        Request([1, 0], 2),
        Request([0, -1], 1),
        Request([0, 2], 1),
        Request([0] * 302, 1),
        Request([0.5, 1], 1),
    ],
)
def test_invalid_requests(req):
    with pytest.raises(ValueError):
        Scorer(bigram()).score([req])


def test_nan():
    m = bigram()
    m.state = m.state.at[0, 1].set(jnp.nan)
    with pytest.raises(FloatingPointError):
        Scorer(m).score([Request([0, 1], 1)])


def test_question_normalization_and_seed():
    encode = {"x": [0], " a": [0], " b": [1, 0, 1]}.__getitem__
    items = [Question("x", ["a", "b"], 1)] * 10
    result = multiple_choice(Scorer(bigram()), items, encode, 4, 42)
    assert result["accuracy"] == 1
    assert result["accuracy_per_token"] == 1
    # A longer high-probability answer can lose on total likelihood.
    long = {"x": [0], " a": [0], " b": [1, 0] * 8}.__getitem__
    other = multiple_choice(Scorer(bigram()), items, long, 4, 42)
    assert other["accuracy"] == 0
    assert other["accuracy_per_token"] == 1
    assert result["sample_sha256"] == other["sample_sha256"]


def test_perplexity_and_tail(tmp_path):
    ids = np.array([0, 1, 0, 1, 0, 0], dtype="<u2")
    path = tmp_path / "val.npy"
    np.save(path, ids)
    result = perplexity(Scorer(bigram()), path, window=2)
    expected = (
        2 * np.logaddexp(0, -1) + 2 * np.logaddexp(0, -2) + np.logaddexp(0, 1)
    ) / 5
    assert result["tokens"] == 5
    assert result["perplexity"] == pytest.approx(math.exp(expected))
    assert perplexity(Scorer(bigram()), path, window=2, limit=2)["tokens"] == 4
    binary = tmp_path / "val.bin"
    header = np.zeros(256, dtype="<i4")
    header[:3] = 20240520, 1, len(ids)
    binary.write_bytes(header.tobytes() + ids.tobytes())
    assert perplexity(Scorer(bigram()), binary, window=2) == result
    binary.write_bytes(header.tobytes())
    with pytest.raises(ValueError):
        read_tokens(binary)


def test_report(tmp_path, monkeypatch, capsys):
    import jax

    m = bigram()
    m.mesh = jax.sharding.Mesh(jax.devices()[:1], ("devices",))
    monkeypatch.setattr("jaxpt_evals.cli.load", lambda *a, **kw: (m, {}))
    path = tmp_path / "val.npy"
    np.save(path, [0, 1, 0, 1])
    report = tmp_path / "report.json"
    args = [
        "--backend",
        "tiny_moe",
        "--checkpoint",
        "stub",
        "--tasks",
        "ppl",
        "--shard",
        str(path),
        "--output",
        str(report),
    ]
    main(args)
    result = json.loads(capsys.readouterr().out)
    assert result == json.loads(report.read_text())
    assert result["tasks"]["ppl"]["scored_tokens"] == 3
    with pytest.raises(SystemExit):
        main(args)


def test_custom_jsonl(tmp_path):
    from jaxpt_evals.tasks import questions

    path = tmp_path / "custom.jsonl"
    path.write_text(
        json.dumps({"prompt": "x", "choices": ["a", "b"], "answer": 1}) + "\n"
    )
    assert list(questions("custom", path)) == [Question("x", ["a", "b"], 1)]


def test_corrupt_cache_fails_closed(tmp_path):
    from jaxpt_evals.tasks import SOURCES, dataset

    _, expected = SOURCES["arc-easy"]
    (tmp_path / f"arc-easy-{expected[:12]}.parquet").write_bytes(b"interrupted")
    with pytest.raises(ValueError, match="Checksum"):
        dataset("arc-easy", tmp_path)

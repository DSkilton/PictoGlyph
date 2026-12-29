import json

import numpy as np
import pytest
import torch

from pictoglyphml.experiments import attention_pilot as pilot


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("heads,kv", pilot.LAYOUTS.values())
def test_masked_attention_matches_manual_head_groups(heads, kv):
    torch.manual_seed(42)
    block = pilot.SelfAttention(heads, kv)
    states = torch.randn(2, 9, pilot.WIDTH, requires_grad=True)
    visible = torch.tensor([[False, False, True, True, True, True, False, False, False], [True] * 9])
    output = block(states, visible)
    dim = pilot.WIDTH // heads
    queries = block.query(states).split(dim, -1)
    keys = block.key(states).split(dim, -1)
    values = block.value(states).split(dim, -1)
    outputs = []
    for i, query in enumerate(queries):
        group = i // (heads // kv)
        scores = query @ keys[group].transpose(-1, -2) / dim**0.5
        weights = scores.masked_fill(~visible[:, None, :], -torch.inf).softmax(-1)
        outputs.append(weights @ values[group])
    torch.testing.assert_close(output, block.output(torch.cat(outputs, dim=-1)))
    output[:, 4].square().sum().backward()
    assert not states.grad[~visible].any()
    assert states.grad[:, 3].abs().sum() and states.grad[:, 5].abs().sum()


@pytest.mark.parametrize("heads,kv", [(0, 1), (7, 1), (8, 3), (8, 0)])
def test_invalid_head_layout_is_rejected(heads, kv):
    with pytest.raises(ValueError):
        pilot.SelfAttention(heads, kv)


def test_train_only_inventory_runs_and_hidden_answers():
    records = [
        dict(corpus="linear-a", group="a", split="train", sequences=[["p", "q", "r"], ["p", "q"]]),
        dict(corpus="linear-a", group="b", split="validation", sequences=[["p", "new", "r"]]),
    ]
    panel = pilot.p123._data(pilot.features.partition(records), "full")["linear-a"]
    train, labels = panel["train"]
    query, target = panel["validation"]
    assert panel["tokens"] == ["p", "q", "r"]
    assert labels.tolist() == [1] and target.tolist() == [-1]
    assert train.tolist() == query.tolist() == [[-2, -2, -2, 0, 2, -2, -2, -2]]
    net = pilot.GapReader({"linear-a": panel["tokens"]}, 8, 2)
    assert torch.equal(net("linear-a", query), net("linear-a", train))
    assert pilot.score("linear-a", "ties", np.ones((2, 2)), torch.tensor([1, -1]))["top1"] == 0.25


def test_test_rows_and_shared_sections_are_rejected():
    data = pilot.fixture()
    data[-1]["split"] = "test"
    with pytest.raises(ValueError, match="held-out"):
        pilot.experiment(data)
    with pytest.raises(ValueError, match="cross partitions"):
        pilot.experiment([dict(corpus="rosetta-H", group="H:1", split="train", sequences=[["a", "b", "a"]]),
                          dict(corpus="rosetta-G", group="G:1", split="validation", sequences=[["a", "b", "a"]])])


def test_same_questions_per_layout_reproducible_and_parameter_counts():
    data = pilot.fixture()
    result = pilot.experiment(data, epochs=1, seeds=[17, 29])
    assert result == pilot.experiment(data, epochs=1, seeds=[17, 29])
    assert len(result["rows"]) == 2 + 6 * 2
    assert all((row["n"], row["unsupported"]) == (144, 1) for row in result["rows"])
    assert all(0 <= row["top1"] <= row["top3"] <= 143 / 144 for row in result["rows"])
    sizes = {name: values["parameters"] for name, values in result["models"].items()}
    assert sizes["mha4"] == sizes["mha8"] == sizes["mha16"] > sizes["gqa8_2"] > sizes["mqa8_1"]
    assert result["reserved_test_evaluated"] is False


def test_split_jsonl_selected_arm_and_no_overwrite(tmp_path, monkeypatch):
    path = tmp_path / "split.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in pilot.fixture()), encoding="utf-8")
    report = tmp_path / "report.json"
    args = ["attention_pilot", "--records", str(path), "--arm", "selected", "--epochs", "1", "--output", str(report)]
    monkeypatch.setattr("sys.argv", args)
    pilot.main()
    result = json.loads(report.read_bytes())
    assert result["source"]["kind"] == "development-jsonl"
    assert result["settings"]["arm"] == "selected"
    assert 0 < result["training"]["linear-a"]["parents"] < 80
    assert all(row["n"] == 144 for row in result["rows"])
    assert "sequences" not in report.read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        pilot.main()


def test_same_bigru_weights_as_p123_for_seed_17():
    panels = pilot.p123._data(pilot.features.partition(pilot.fixture()), "full")
    expected = pilot.p123._fit(panels, True, "cpu", 1)
    torch.manual_seed(17)
    net = pilot.p123.SequenceModel({k: p["tokens"] for k, p in panels.items()}, bidirectional=True)
    actual = pilot.fit(net, {k: p["train"] for k, p in panels.items()}, 1, 17)
    for key, weights in expected.state_dict().items():
        torch.testing.assert_close(weights, actual.state_dict()[key], rtol=0, atol=0)


def test_cache_requires_development_marker(tmp_path, monkeypatch):
    from argparse import Namespace

    args = Namespace(cache=tmp_path)
    monkeypatch.setattr(pilot.sources, "from_cache", lambda root: (pilot.fixture(), {"reserved_test_evaluated": True}))
    with pytest.raises(ValueError, match="development"):
        pilot.read_input(args)

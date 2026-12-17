from pictoglyphml.operations.integration_smoke import model_smoke


def test_cpu_models_forward_backward_and_vectors():
    report = model_smoke('cpu')
    assert set(report) == {'cnn', 'hybrid'}
    for value in report.values():
        assert value['logits_shape'] == [4, 4]
        assert value['embedding_shape'] == [4, 128]

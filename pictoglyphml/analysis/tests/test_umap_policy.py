from pictoglyphml.analysis.umap_policy import legacy_umap


def test_new_api_uses_legacy_layout():
    def factory(n_components, compatibility_layout=None):
        return n_components, compatibility_layout
    assert legacy_umap(factory, n_components=2) == (2, True)


def test_old_api_keeps_existing_parameters():
    def factory(n_components):
        return n_components
    assert legacy_umap(factory, n_components=3) == 3


def test_explicit_policy_is_respected():
    def factory(compatibility_layout=None):
        return compatibility_layout
    assert legacy_umap(factory, compatibility_layout=False) is False

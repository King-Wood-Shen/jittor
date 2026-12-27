import jittor as jt


def test_embedding_pretrained_storage_and_options():
    source = jt.array([[1., 2.], [3., 4.], [5., 6.]])
    source.requires_grad = True
    frozen = jt.nn.Embedding.from_pretrained(source, padding_idx=-1)
    assert frozen.num_embeddings == 3 and frozen.embedding_dim == 2
    assert frozen.padding_idx == 2
    assert not frozen.weight.requires_grad and source.requires_grad
    assert frozen.weight is not source and frozen.weight.dtype == source.dtype
    assert frozen.weight.raw_ptr == source.raw_ptr
    assert frozen.weight[2, 0].item() == 5.
    source.requires_grad = False
    trainable = jt.nn.Embedding.from_pretrained(
        source, freeze=False, max_norm=2., norm_type=1., scale_grad_by_freq=True, sparse=True
    )
    assert trainable.weight.requires_grad and not source.requires_grad
    assert trainable.max_norm == 2. and trainable.norm_type == 1.
    assert trainable.scale_grad_by_freq and trainable.sparse
    assert trainable.weight.raw_ptr == source.raw_ptr


def test_embedding_pretrained_rejects_nonmatrix():
    try:
        jt.nn.Embedding.from_pretrained(jt.zeros((2, 3, 1)))
    except AssertionError as error:
        assert "2-dimensional" in str(error)
    else:
        raise AssertionError("accepted rank-three embedding weights")

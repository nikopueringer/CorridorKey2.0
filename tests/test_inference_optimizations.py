"""Numerical oracles for the PR24/25 adaptations, including actual Metal ops."""
import copy
from types import SimpleNamespace
import pytest
import torch
from torch.nn import functional as F
from corridorkey import blocks
from corridorkey.rope import RoPE2D, RoPE3D
from corridorkey.rvm import _GatedTransformerCore
from corridorkey.mps_linear import preserve_mps_linear_bias

@pytest.fixture(params=['cpu', 'mps', 'cuda'])
def device(request):
    name = request.param
    if name == 'mps' and not torch.backends.mps.is_available(): pytest.skip('Metal required')
    if name == 'cuda' and not torch.cuda.is_available(): pytest.skip('CUDA required')
    return name


def test_padded_attention_matches_boolean_mask_and_slices(device):
    torch.manual_seed(10)
    # Two images, four windows each; edge rectangles differ in both axes.
    q, k, v = [torch.randn(8, 2, 2*4*4, 8, device=device) for _ in range(3)]
    valid = torch.zeros(8, 32, dtype=torch.bool, device=device)
    for i in range(8):
        h,w=divmod(i%4,2)
        view=valid[i].view(2,4,4);view[:,:3 if h else 4,:2 if w else 4]=True
    expected=F.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None,None,:])
    actual=torch.cat([blocks._sdpa_padded_windows(q[a:b],k[a:b],v[a:b],T_w=2,H=7,W=6,H_w=4,W_w=4,start=a)
                      for a,b in [(0,3),(3,6),(6,8)]])
    mask=valid[:,None,:,None].expand_as(actual)
    torch.testing.assert_close(actual[mask],expected[mask],atol=2e-6,rtol=2e-5)


def test_cswin_sliced_projection_keeps_nonzero_bias(device):
    torch.manual_seed(19)
    module=blocks.CSwinAttention3D(32,4).eval()
    torch.nn.init.normal_(module.proj.weight,std=.1)
    torch.nn.init.normal_(module.proj.bias,std=.2)
    torch.nn.init.normal_(module.qkv.qkv.bias,std=.5)
    x=torch.randn(1,3,5,7,32)
    with torch.inference_mode():
        expected=module(x)
        candidate=copy.deepcopy(module).to(device)
        preserve_mps_linear_bias(candidate)
        candidate.inference_strip_batch=2
        actual=candidate(x.to(device)).cpu()
    torch.testing.assert_close(actual,expected,atol=2e-5,rtol=2e-4)


def test_rvm_gates_match_original_recurrence_across_chunks(device):
    torch.manual_seed(11)
    core=_GatedTransformerCore(32,4,8,64,1).eval().to(device)
    preserve_mps_linear_bias(core)
    x=torch.randn(1,5,7,32,device=device);initial=torch.randn(1,7,32,device=device)
    with torch.inference_mode():
        state=initial;oracle=[]
        for t in range(5):
            update=torch.sigmoid(core.input_update(x[:,t])+core.state_update(state))
            reset=torch.sigmoid(core.input_reset(x[:,t])+core.state_reset(state))
            h=core.transformer(x[:,t],reset*core.state_layer_norm(state))
            state=(1-update)*state+update*h;oracle.append(state)
        a,carry=core.forward_sequence(x[:,:2],initial)
        b,end=core.forward_sequence(x[:,2:],carry)
    torch.testing.assert_close(torch.cat([a,b],1),torch.stack(oracle,1),atol=2e-6,rtol=2e-5)
    torch.testing.assert_close(end,state,atol=2e-6,rtol=2e-5)

@pytest.mark.parametrize('cls,shape',[(RoPE2D,(5,7)),(RoPE3D,(3,5,7))])
@torch.no_grad()
def test_rope_cache_lifecycle(cls,shape,device):
    rope=cls(16).eval().to(device)
    first=rope.get_cos_sin(*shape)
    assert rope.get_cos_sin(*shape)[0] is first[0]
    rope.to(dtype=torch.float16)
    assert not rope._cos_sin_cache
    rope.get_cos_sin(*shape);rope.train()
    assert not rope._cos_sin_cache
    rope.get_cos_sin(*shape)
    assert not rope._cos_sin_cache


def test_cpu_never_skips_query_bound():
    q=torch.rand(1,2,8,16)
    assert not blocks._has_fused_sdpa(q,q,q)

@pytest.mark.parametrize('overlap', [1,2,3])
def test_alpha_head_keeps_bias_and_matches_full_channels(device,overlap):
    from corridorkey.stage1 import Stage1
    torch.manual_seed(23)
    dep=blocks.Depatchify(16,4,4,overlap_mult=overlap,zero_init_all=False).eval().to(device)
    preserve_mps_linear_bias(dep)
    x=torch.randn(3,16,3,5,device=device)
    with torch.inference_mode():
        expected=dep(x)[:,0:1]
        actual=Stage1._run_aux_depatchify(SimpleNamespace(aux_depatchify=dep),x,alpha_only=True)
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)

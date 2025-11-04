import sys
import os

# Ensure project root and code/ are on sys.path so `import sampling` and
# other modules work regardless of current working directory.
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
code_dir = os.path.join(repo_root, 'code')
sys.path.insert(0, code_dir)
sys.path.insert(0, repo_root)

print('sys.path head:', sys.path[:3])
print('Current working directory:', os.getcwd())

# First test: import pure-Python sampling to verify visibility (does not need torch)
try:
    # 修正导入语句 - 直接导入sampling
    import sampling
    print('imported sampling module:', sampling)
    # small functional check
    S = sampling.sample_negative_ByUser([0, 1], 10, [[1, 2], [3, 4]], 1)
    print('sampling returned shape', S.shape)
except Exception as e:
    print('sampling import/test failed:', repr(e))
    import traceback
    traceback.print_exc()

# Next: try to import world/register and run full model test if torch available
try:
    import world
    import register
    print('WORLD config summary:')
    print('dataset:', world.dataset, 'model:', world.model_name)
    dataset = register.dataset
    print('dataset n_users, m_items:', dataset.n_users, getattr(dataset, 'm_items', 'unknown'))
except Exception as e:
    print('skipping dataset/model part: could not import world/register -', repr(e))
    import traceback
    traceback.print_exc()

# If torch is installed, run a forward pass test
try:
    import torch
except Exception:
    torch = None

if torch is None:
    print('torch not available; skipping model forward test')
else:
    try:
        model_cls = register.MODELS[world.model_name]
        model = model_cls(world.config, dataset)
        model = model.to(world.device)
        if 'S' in locals() and S.size > 0:
            user_tensor = torch.LongTensor(S[:, 0]).to(world.device)
            item_tensor = torch.LongTensor(S[:, 1]).to(world.device)
            with torch.no_grad():
                out = model.forward(user_tensor, item_tensor)
            print('forward output shape:', out.shape)
            print('forward outputs (first 5):', out[:5])
    except Exception as e:
        print('model forward test failed:', repr(e))
        import traceback
        traceback.print_exc()

print('smoke test done')
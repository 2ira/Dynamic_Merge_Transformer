"""
Quick Test Script
快速测试所有组件是否正常工作
在运行完整实验前使用
"""

import torch
import sys
import os
from pathlib import Path

# 添加src目录到path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

def test_imports():
    """测试所有必要的import"""
    print("Testing imports...")
    try:
        from model import DynamicMergeTransformer, LightweightProxy, count_parameters
        from baselines import StandardTransformer, FixedMergeTransformer
        print("  ✅ Models imported successfully")
    except Exception as e:
        print(f"  ❌ Failed to import models: {e}")
        return False
    
    try:
        from transformers import GPT2Tokenizer
        print("  ✅ Transformers imported successfully")
    except Exception as e:
        print(f"  ❌ Failed to import transformers: {e}")
        print("  💡 Run: pip install transformers")
        return False
    
    return True


def test_model_creation():
    """测试模型创建"""
    print("\nTesting model creation...")
    
    try:
        from model import DynamicMergeTransformer, count_parameters
        
        # 创建小模型
        model = DynamicMergeTransformer(
            vocab_size=1000,
            d_model=64,
            n_layers=2,
            n_heads=2,
            use_proxy=True,
        )
        
        params = count_parameters(model)
        print(f"  ✅ Dynamic Merge Transformer created")
        print(f"     Parameters: {params['total_M']:.2f}M")
        
        return True
    except Exception as e:
        print(f"  ❌ Failed to create model: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_forward_pass():
    """测试前向传播"""
    print("\nTesting forward pass...")
    
    try:
        from model import DynamicMergeTransformer
        
        model = DynamicMergeTransformer(
            vocab_size=1000,
            d_model=64,
            n_layers=2,
            n_heads=2,
            use_proxy=True,
        )
        
        # Dummy input
        batch_size = 2
        seq_len = 16
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        labels = torch.randint(0, 1000, (batch_size, seq_len))
        
        # Forward
        loss, logits = model(input_ids, labels)
        
        print(f"  ✅ Forward pass successful")
        print(f"     Input shape: {input_ids.shape}")
        print(f"     Output shape: {logits.shape}")
        print(f"     Loss: {loss.item():.4f}")
        
        return True
    except Exception as e:
        print(f"  ❌ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_backward_pass():
    """测试反向传播"""
    print("\nTesting backward pass...")
    
    try:
        from model import DynamicMergeTransformer
        
        model = DynamicMergeTransformer(
            vocab_size=1000,
            d_model=64,
            n_layers=2,
            n_heads=2,
            use_proxy=True,
        )
        
        # Dummy input
        input_ids = torch.randint(0, 1000, (2, 16))
        labels = torch.randint(0, 1000, (2, 16))
        
        # Forward
        loss, logits = model(input_ids, labels)
        
        # Backward
        loss.backward()
        
        # 检查梯度
        has_grad = False
        for name, param in model.named_parameters():
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_grad = True
                break
        
        if has_grad:
            print(f"  ✅ Backward pass successful")
            print(f"     Gradients computed correctly")
        else:
            print(f"  ⚠️  Backward pass completed but no gradients found")
        
        return True
    except Exception as e:
        print(f"  ❌ Backward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_merge_info():
    """测试merge info返回"""
    print("\nTesting merge info...")
    
    try:
        from model import DynamicMergeTransformer
        
        model = DynamicMergeTransformer(
            vocab_size=1000,
            d_model=64,
            n_layers=2,
            n_heads=2,
            use_proxy=True,
        )
        model.eval()
        
        input_ids = torch.randint(0, 1000, (2, 16))
        
        with torch.no_grad():
            loss, logits, merge_info = model(input_ids, return_merge_info=True)
        
        print(f"  ✅ Merge info returned successfully")
        print(f"     Initial length: {merge_info['sequence_lengths'][0]}")
        print(f"     Final length: {merge_info['sequence_lengths'][-1]}")
        print(f"     Compression: {merge_info['sequence_lengths'][-1] / merge_info['sequence_lengths'][0]:.2f}x")
        
        return True
    except Exception as e:
        print(f"  ❌ Merge info test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_baselines():
    """测试baseline模型"""
    print("\nTesting baseline models...")
    
    try:
        from baselines import StandardTransformer, FixedMergeTransformer
        
        # Standard Transformer
        model_std = StandardTransformer(
            vocab_size=1000,
            d_model=64,
            n_layers=2,
            n_heads=2,
        )
        
        input_ids = torch.randint(0, 1000, (2, 16))
        labels = torch.randint(0, 1000, (2, 16))
        
        loss, logits = model_std(input_ids, labels)
        print(f"  ✅ Standard Transformer works")
        
        # Fixed Merge
        model_fixed = FixedMergeTransformer(
            vocab_size=1000,
            d_model=64,
            n_layers=2,
            n_heads=2,
            merge_ratio=0.5,
        )
        
        loss, logits = model_fixed(input_ids, labels)
        print(f"  ✅ Fixed Merge Transformer works")
        
        return True
    except Exception as e:
        print(f"  ❌ Baseline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_tokenizer():
    """测试tokenizer"""
    print("\nTesting tokenizer...")
    
    try:
        from transformers import GPT2Tokenizer
        
        tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        
        text = "Hello, world!"
        tokens = tokenizer.encode(text)
        decoded = tokenizer.decode(tokens)
        
        print(f"  ✅ Tokenizer works")
        print(f"     Original: {text}")
        print(f"     Tokens: {tokens}")
        print(f"     Decoded: {decoded}")
        
        return True
    except Exception as e:
        print(f"  ❌ Tokenizer test failed: {e}")
        print(f"  💡 This will download GPT-2 tokenizer on first run")
        return False


def test_cuda():
    """测试CUDA"""
    print("\nTesting CUDA...")
    
    if torch.cuda.is_available():
        print(f"  ✅ CUDA available")
        print(f"     Device: {torch.cuda.get_device_name(0)}")
        print(f"     Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        # 测试GPU运算
        try:
            x = torch.randn(1000, 1000).cuda()
            y = x @ x.T
            print(f"  ✅ GPU computation works")
        except Exception as e:
            print(f"  ⚠️  CUDA available but computation failed: {e}")
            return False
        
        return True
    else:
        print(f"  ⚠️  CUDA not available, will use CPU")
        print(f"  💡 Training will be slower on CPU")
        return False


def test_flops_calculation():
    """测试FLOPs计算"""
    print("\nTesting FLOPs calculation...")
    
    try:
        from model import DynamicMergeTransformer
        from baselines import StandardTransformer
        
        model_dynamic = DynamicMergeTransformer(
            vocab_size=1000,
            d_model=64,
            n_layers=2,
            n_heads=2,
            use_proxy=True,
        )
        
        model_standard = StandardTransformer(
            vocab_size=1000,
            d_model=64,
            n_layers=2,
            n_heads=2,
        )
        
        seq_len = 128
        flops_dynamic = model_dynamic.count_flops(seq_len)
        flops_standard = model_standard.count_flops(seq_len)
        
        print(f"  ✅ FLOPs calculation works")
        print(f"     Dynamic Merge: {flops_dynamic / 1e9:.3f}G")
        print(f"     Standard: {flops_standard / 1e9:.3f}G")
        print(f"     Reduction: {(1 - flops_dynamic / flops_standard) * 100:.1f}%")
        
        return True
    except Exception as e:
        print(f"  ❌ FLOPs calculation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """运行所有测试"""
    print("=" * 60)
    print("Quick Test Suite")
    print("=" * 60)
    
    tests = [
        ("Imports", test_imports),
        ("Model Creation", test_model_creation),
        ("Forward Pass", test_forward_pass),
        ("Backward Pass", test_backward_pass),
        ("Merge Info", test_merge_info),
        ("Baselines", test_baselines),
        ("Tokenizer", test_tokenizer),
        ("CUDA", test_cuda),
        ("FLOPs Calculation", test_flops_calculation),
    ]
    
    results = []
    for test_name, test_func in tests:
        result = test_func()
        results.append((test_name, result))
    
    # 总结
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status:10} {test_name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Ready to run experiments.")
        print("\nNext steps:")
        print("  1. Run: ./run_experiments.sh")
        print("  2. Or manually: python train.py --help")
        return 0
    else:
        print("\n⚠️  Some tests failed. Please fix before running experiments.")
        return 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)

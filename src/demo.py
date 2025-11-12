import torch
from trans import make_model, MultiHeadAttention


def visualize_attention(device):
    """可视化注意力权重"""
    # 创建一个简单的例子
    model = make_model(src_vocab=100, tgt_vocab=100, N=2, d_model=64, num_heads=4,device=device)

    # 创建一些示例数据
    batch_size = 1
    seq_len = 5
    d_model = 64

    # 随机输入
    x = torch.randn(batch_size, seq_len, d_model,device=device)

    # 创建注意力层
    attention = MultiHeadAttention(d_model=64, num_heads=4,device=device)

    # 计算注意力
    with torch.no_grad():
        output = attention(x, x, x)

    print("注意力机制演示完成！")
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output[0].shape}")

    return model


def test_model_inference(device):
    """测试模型推理"""
    # 创建模型
    model = make_model(src_vocab=1000, tgt_vocab=1000, N=2, d_model=128, num_heads=4,device=device)

    # 创建示例输入
    batch_size = 2
    src_seq_len = 10
    tgt_seq_len = 8

    src = torch.randint(0, 1000, (batch_size, src_seq_len),device=device)
    tgt = torch.randint(0, 1000, (batch_size, tgt_seq_len),device=device)

    # 创建mask
    src_mask = torch.ones(batch_size, 1, src_seq_len,device=device)
    tgt_mask = torch.tril(torch.ones(tgt_seq_len, tgt_seq_len,device=device)).unsqueeze(0).expand(batch_size, -1, -1)

    # 前向传播
    model.eval()
    with torch.no_grad():
        output = model(src, tgt, src_mask, tgt_mask)

    print("\n模型推理测试完成！")
    print(f"源序列形状: {src.shape}")
    print(f"目标序列形状: {tgt.shape}")
    print(f"输出形状: {output.shape}")

    return output


def show_model_summary():
    """显示模型摘要"""
    model = make_model(src_vocab=1000, tgt_vocab=1000, N=2, d_model=256, num_heads=8)

    print("\n" + "=" * 50)
    print("TRANSFORMER 模型摘要")
    print("=" * 50)

    # 计算参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"总参数数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")

    # 显示模型结构
    print("\n模型结构:")
    print(model)

    return model


if __name__ == "__main__":
    device = torch.device('cuda')
    print("🤖 Transformer 模型演示")
    print("=" * 50)

    # 1. 显示模型摘要
    model = show_model_summary()

    # 2. 测试注意力机制
    print("\n🔍 测试注意力机制...")
    visualize_attention(device)

    # 3. 测试模型推理
    print("\n🚀 测试模型推理...")
    output = test_model_inference(device)

    print("\n✅ 所有测试完成！")
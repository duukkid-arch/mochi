"""
Mochi V1.0 - 命令行实时对话入口
跑这个: python -m mochi.main
"""

import sys
from mochi.agent import MochiAgent


def main():
    print("=" * 60)
    print("  Mochi V1.0 - 你的电子小精灵")
    print("=" * 60)
    print()
    
    agent = MochiAgent()
    
    # 首次运行: 灌入示例记忆 (可选)
    first_run = input("[首次启动? 灌入示例记忆? y/n]: ").strip().lower()
    if first_run == "y":
        agent.memory.bootstrap_with_examples()
        print()
    
    print("可以开始聊天啦~ 输入 'quit' 退出")
    print("-" * 60)
    
    while True:
        try:
            user_input = input("\n主人: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "bye"):
                print("\nMochi: 拜拜主人~ zzz ✨")
                break
            
            response = agent.chat(user_input)
            print(f"Mochi: {response}")
        
        except KeyboardInterrupt:
            print("\n\nMochi: 主人去哪儿了~ 拜拜 ✨")
            break
        except Exception as e:
            print(f"\n[错误] {e}")


if __name__ == "__main__":
    main()
from load_memory import load_memory
from load_memory import MEMORY_PATH

# print(MEMORY_PATH)
# print(MEMORY_PATH.exists())


state = load_memory({"user_text": "鸡蛋，番茄"})

print(state)
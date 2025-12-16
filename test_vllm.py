from vllm import LLM

llm = LLM("Qwen/Qwen2.5-7B-Instruct", tensor_parallel_size=1)
print(llm.generate("Hello!"))

from ollama import OllamaClient

client = OllamaClient(host="http://localhost:11434")
models = client.list_models()
print(models)

import random
from locust import HttpUser, between, task

SIMPLE_PROMPTS = [
    "What time is it?",
    "Hello, how are you?",
    "What is 2 + 2?",
    "Say hi.",
    "Tell me a joke.",
]

COMPLEX_PROMPTS = [
    "Explain the difference between TCP and UDP protocols in detail.",
    "Analyze the trade-offs between microservices and monolithic architectures.",
    "Write a Python implementation of a least recently used (LRU) cache.",
    "Compare and contrast supervised and unsupervised machine learning.",
    "Explain how transformer models work, including the attention mechanism.",
]


class GatewayUser(HttpUser):
    wait_time = between(0.5, 2.0)

    @task(3)
    def simple_completion(self):
        prompt = random.choice(SIMPLE_PROMPTS)
        self.client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": prompt}]},
            name="/v1/chat/completions [simple]",
        )

    @task(1)
    def complex_completion(self):
        prompt = random.choice(COMPLEX_PROMPTS)
        self.client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": prompt}]},
            name="/v1/chat/completions [complex]",
        )

    @task(1)
    def health_check(self):
        self.client.get("/health", name="/health")

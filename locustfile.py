from locust import HttpUser, task, between
import random

class LoadTestingUser(HttpUser):
    host = "http://localhost:8000"      # ← ДОБАВЛЯЕМ ЭТУ СТРОКУ
    wait_time = between(0.5, 2.0)

    @task(3)
    def healthcheck(self):
        self.client.get("/health", name="health")

    @task(1)
    def predict(self):
        payload = {
            "mean_radius": round(random.uniform(5.0, 25.0), 2),
            "mean_texture": round(random.uniform(5.0, 40.0), 2),
            "mean_perimeter": round(random.uniform(30.0, 200.0), 2),
            "mean_area": round(random.uniform(200.0, 2000.0), 2),
            "mean_smoothness": round(random.uniform(0.05, 0.2), 3),
        }
        self.client.post("/predict", json=payload, name="predict")

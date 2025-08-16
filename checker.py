import requests
import json

url = "https://openrouter.ai/api/v1/credits"
headers = {"Authorization": "Bearer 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"}
response = requests.get(url, headers=headers)
print(response.json())

# response = requests.get(
#   url="https://openrouter.ai/api/v1/key",
#   headers={
#     "Authorization": f"Bearer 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"
#   }
# )

# print(json.dumps(response.json(), indent=2))

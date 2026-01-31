from google import genai
import os

client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"), http_options={'api_version': 'v1alpha'})

print("v1alpha models:")
for model in client.models.list():
    print(model.name)

client_beta = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"), http_options={'api_version': 'v1beta'})
print("\nv1beta models:")
for model in client_beta.models.list():
    print(model.name)

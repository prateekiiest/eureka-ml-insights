#!/usr/bin/env python3
"""Test NVIDIA API connection with a simple text prompt."""

import json
from openai import OpenAI

# Load API key
with open("keys/keys.json", "r") as f:
    keys = json.load(f)
    api_key = keys["your_nvidia_api_key_name"]

# Create client
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=api_key
)

# Test simple text completion
try:
    print("Testing NVIDIA API with simple text prompt...")
    response = client.chat.completions.create(
        model="qwen/qwen2.5-7b-instruct",
        messages=[
            {"role": "user", "content": "What is 2+2? Answer with just the number."}
        ],
        temperature=0.6,
        top_p=0.95,
        max_tokens=100
    )
    
    print(f"✓ API Connection Successful!")
    print(f"Response: {response.choices[0].message.content}")
    print(f"Model: {response.model}")
    print(f"Tokens used: {response.usage.total_tokens if response.usage else 'N/A'}")
    
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()

import boto3
import json
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

def call_nova_lite(system_prompt, user_text):
    """
    Helper function to send a request to Amazon Nova Lite.
    """
    # We explicitly pass the credentials from the .env file to the client
    # This fixes the "Security Token Invalid" error
    client = boto3.client(
        'bedrock-runtime', 
        region_name='us-east-1',
        aws_access_key_id=os.getenv("aws_access_key_id"),
        aws_secret_access_key=os.getenv("aws_secret_access_key"),
        aws_session_token=os.getenv("aws_session_token")
    )
    
    payload = {
        "system": [{"text": system_prompt}],
        "messages": [
            {
                "role": "user",
                "content": [{"text": user_text}]
            }
        ],
        "inferenceConfig": {
            "temperature": 0,
            "max_new_tokens": 500
        }
    }

    try:
        response = client.invoke_model(
            modelId="amazon.nova-lite-v1:0",
            body=json.dumps(payload),
            contentType="application/json",
            accept="application/json"
        )
        print(response)
        response_body = json.loads(response['body'].read())
        return response_body['output']['message']['content'][0]['text']

    except Exception as e:
        # Print the error to the console so you can see it
        print(f"DEBUG ERROR: {e}")
        return None
"""Entrée Bedrock AgentCore. Le même code sert aussi dans Lambda."""

from bedrock_agentcore.runtime import BedrockAgentCoreApp

from app.firesense_agent import lambda_handler


app = BedrockAgentCoreApp()


@app.entrypoint
def invoke(payload):
    return lambda_handler(payload, None)


if __name__ == "__main__":
    app.run()

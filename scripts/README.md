# Operational scripts

These scripts provide bounded integration checks and are exposed through
`just` recipes. They do not implement the evaluation harness.

- `llama_mcp_smoke.py`: gives an OpenAI-compatible model the canary MCP's live
  tool schemas, executes requested tool calls, and checks for a final response.

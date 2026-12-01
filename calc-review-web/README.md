# Calculator Review web tool (CalcReviewWeb)

Team web app on AWS Lambda + API Gateway + Cognito. It creates AWS Pricing Calculator estimates from a typed requirement
or any uploaded inventory (RVTools, server list, GCP/Azure/AWS bill, usage report, any Excel/CSV), then reviews them.
AI: Amazon Nova 2 Lite on Bedrock.

## Files
| File | Purpose |
|---|---|
| `app.py` | Lambda handler: routes, background jobs, estimate review |
| `chat.py` | Chat assistant (asks questions, starts the estimate) |
| `sizing.py`, `ai_sizing.py` | Server inventory parsing and AI sizing |
| `digest.py`, `mapper.py` | Any inventory / typed requirement → AWS bill of materials |
| `calc_estimator.py` | AWS Pricing Calculator MCP: builds the calculator link, auto-repairs fields |
| `index.html` | Web page |
| `Dockerfile` | Lambda container image (Python 3.12 + Node for the calculator MCP) |
| `pipeline.yaml` | One-time CloudFormation for the CI/CD pipeline |

## Deployment
Any push to `main` that changes this folder runs the `calc-review-web-pipeline` CodePipeline: it builds the image
(adding `agentic-ai-business-case/calculator-review-agent/src/calculator_review_agent`), pushes it to the
`calc-review-web` ECR repo and updates the `calc-review-web-v2` Lambda. No CloudFormation update is needed for code changes.

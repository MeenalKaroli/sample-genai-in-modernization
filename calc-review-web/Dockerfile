# Calculator Review web app: Python Lambda + Node.js runtime for the AWS Pricing Calculator MCP server
FROM public.ecr.aws/docker/library/node:22-slim AS node
WORKDIR /opt/calcmcp
RUN npm init -y >/dev/null && npm install --omit=dev --no-audit --no-fund sample-aws-pricing-calculator-mcp@1.3.8

FROM public.ecr.aws/lambda/python:3.12
RUN dnf install -y libstdc++ && dnf clean all
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /opt/calcmcp /opt/calcmcp
RUN node --version && test -f /opt/calcmcp/node_modules/sample-aws-pricing-calculator-mcp/dist/mcp-server.js
RUN pip install --no-cache-dir "mcp==2.3.0" "openpyxl>=3.1" "requests>=2.31"
COPY calculator_review_agent ${LAMBDA_TASK_ROOT}/calculator_review_agent
COPY app.py sizing.py calc_estimator.py ai_sizing.py chat.py digest.py mapper.py sessions.py index.html ${LAMBDA_TASK_ROOT}/
ENV HOME=/tmp NODE_BIN=/usr/local/bin/node
CMD ["app.handler"]

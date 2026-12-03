# AWS deployment validation

The ROP prediction API was deployed and tested on Amazon ECS Fargate.

## Deployment
- Region: us-east-1
- Cluster: drilling-rop-cluster
- Task definition: drilling-rop-api:2
- Resources: 0.5 vCPU and 1 GiB memory
- Container image stored in Amazon ECR
- GitHub Actions authenticated to AWS using OIDC
- Inbound TCP port 8000 restricted to the tester's public IP
- Application logs sent to CloudWatch: /ecs/drilling-rop-api
- Log retention: 7 days

## Results
- GET /health returned HTTP 200 with {"status":"ok"}.
- POST /predict with synthetic inputs within training ranges returned
  approximately 22.85 m/h and model_version "1.0".
- POST /predict with missing inputs returned HTTP 422.
- CloudWatch logs confirmed successful requests and input rejection.
- The task was manually stopped after testing; clean shutdown was logged.

These checks validate deployment and API behavior, not model accuracy
or suitability for operational drilling decisions.

## Demo status
The demo task is stopped. Its previous public IP is no longer an active
project endpoint. The saved image and task definition can be reused.

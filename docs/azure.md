# Deploying to Azure (optional)

This guide runs the API on Azure Container Apps with Azure OpenAI and Azure AI Search. Only environment variables
change. **It has not been run against a live subscription**; the adapters are tested with fakes only.

These services cost money. Check the [pricing calculator](https://azure.microsoft.com/pricing/calculator/) first, and
delete the resource group when you finish (last step).

## What changes

| Part | Local | Azure |
|---|---|---|
| LLM | `LLM_PROVIDER=ollama` | `LLM_PROVIDER=azure` |
| Embeddings | `EMBEDDING_PROVIDER=local` | `EMBEDDING_PROVIDER=azure` |
| Vector store | `VECTOR_STORE=chroma` | `VECTOR_STORE=azure` |
| Reranker | `RERANKER=local` | `RERANKER=local` (runs inside the container) |

Each embedding model gets its own index, so switching never mixes vectors. You must ingest again after switching.

## 1. Create the resources

Commands are for Bash (Azure Cloud Shell works). Pick a region where your chosen models are available, and choose
globally unique names.

```bash
RG=rg-arabic-rag; LOC=swedencentral
ACR=<registry-name>; SEARCH=<search-name>; AOAI=<openai-name>

az login
az group create -n $RG -l $LOC
az acr create -g $RG -n $ACR --sku Basic
az search service create -g $RG -n $SEARCH --sku basic -l $LOC
az cognitiveservices account create -g $RG -n $AOAI -l $LOC --kind OpenAI --sku S0 --custom-domain $AOAI
```

In the Azure AI Foundry portal, deploy one chat model that supports structured outputs and one embedding model. Note
the two **deployment names**.

## 2. Fill in `.env` on your computer

```
LLM_PROVIDER=azure
EMBEDDING_PROVIDER=azure
VECTOR_STORE=azure
AZURE_OPENAI_ENDPOINT=https://<openai-name>.openai.azure.com
AZURE_OPENAI_API_KEY=
AZURE_OPENAI_CHAT_DEPLOYMENT=
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=
AZURE_SEARCH_ENDPOINT=https://<search-name>.search.windows.net
AZURE_SEARCH_API_KEY=
API_KEY=
```

Get the keys from the portal, or with `az cognitiveservices account keys list` and `az search admin-key show`. For
`API_KEY`, generate a long random value: `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

## 3. Build the index from your computer

```
pip install -r requirements-azure.txt
python -m src.ingest
python -m evals.run_evals
```

New documents can take a few seconds to become searchable. The documents themselves never go into the container image.

## 4. Deploy the API

Load the values from `.env` into your shell first (`set -a; source .env; set +a`). Secrets are stored as Container Apps
secrets and referenced with `secretref:`, so they do not appear in the app's plain settings.

```bash
az acr build -r $ACR -t arabic-rag:v1 .
az containerapp env create -g $RG -n rag-env -l $LOC

az containerapp create -g $RG -n arabic-rag-api --environment rag-env \
  --image $ACR.azurecr.io/arabic-rag:v1 \
  --registry-server $ACR.azurecr.io --registry-identity system \
  --target-port 8000 --ingress external \
  --cpu 2 --memory 4Gi --min-replicas 1 --max-replicas 1 \
  --secrets aoai-key="$AZURE_OPENAI_API_KEY" search-key="$AZURE_SEARCH_API_KEY" api-key="$API_KEY" \
  --env-vars LLM_PROVIDER=azure EMBEDDING_PROVIDER=azure VECTOR_STORE=azure \
    AZURE_OPENAI_ENDPOINT="$AZURE_OPENAI_ENDPOINT" \
    AZURE_OPENAI_CHAT_DEPLOYMENT="$AZURE_OPENAI_CHAT_DEPLOYMENT" \
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT="$AZURE_OPENAI_EMBEDDING_DEPLOYMENT" \
    AZURE_SEARCH_ENDPOINT="$AZURE_SEARCH_ENDPOINT" \
    AZURE_OPENAI_API_KEY=secretref:aoai-key AZURE_SEARCH_API_KEY=secretref:search-key API_KEY=secretref:api-key
```

The container downloads the reranker model at startup, so the first start is slow.

## 5. Test it

```bash
URL=https://$(az containerapp show -g $RG -n arabic-rag-api --query properties.configuration.ingress.fqdn -o tsv)
curl $URL/health
curl -X POST $URL/ask -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"question": "How quickly must a data breach be reported?"}'
```

To use the chat page with it, run Streamlit locally with `API_URL` and `API_KEY` set.

## Before real use

- **Audit log:** the container's disk is temporary. Mount an Azure Files share at `/app/logs` to keep `audit.jsonl`.
- **Access:** use `--ingress internal` or Entra ID authentication instead of a shared key.
- **Keys:** prefer managed identities, or at least give the API a search *query* key once ingestion is done.
- **Data residency:** Law 151/2020 restricts moving personal data across borders. Redaction lowers that risk but does
  not remove it. Get legal advice before processing real personal data.

## Delete everything

```bash
az group delete -n $RG
```

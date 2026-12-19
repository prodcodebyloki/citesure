# Running Langfuse yourself (optional, for the demo video)

Langfuse is open source. To run it locally next to CiteSure:

```bash
git clone https://github.com/langfuse/langfuse.git
cd langfuse
docker compose up -d
# wait until the web container is healthy, then:
curl http://localhost:3000/api/public/health
```

Open http://localhost:3000, create an organisation and a project, copy the
keys, and in CiteSure's `.env` set:

```
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=http://localhost:3000
```

Needs Docker and a reasonably powerful laptop (several cores, 16 GB RAM is
comfortable). For the hosted app, use Langfuse Cloud instead.

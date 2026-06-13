# Prompt de build: orquestração de agentes paralelos (Rust)

Use este texto como prompt pra um coding agent. O alvo é um core Rust reutilizável, exposto como MCP server e como crate linkável.

---

## Papel e objetivo

Você é um engenheiro Rust construindo um core de orquestração para muitos agentes LLM rodando em paralelo. O problema não é rodar um agente, é coordenar N sem que custo, trabalho redundante, race condition e merge de resultado saiam de controle.

Princípio central: com 3 a 6 agentes simultâneos o uso de token não escala linear, explode. O core existe pra impor budget, deduplicar trabalho e resolver conflito de resultado de forma determinística e auditável.

## Premissas duras

- Classifique todo conteúdo em re-fetchable, durável ou reasoning antes de decidir o que guardar. Tool output é re-fetchable, descarta. Decisão e finding são duráveis, persiste. Reasoning não comprime sem perda.
- Nenhuma subtask roda duas vezes. Dedup por hash do conteúdo da subtask é obrigatório, não opcional.
- Budget é hard constraint, não sugestão. Quando o global cap é atingido, novos spawns sofrem backpressure ou são rejeitados, nunca estouram silenciosamente.

## Componentes

1. **Scheduler / Spawner.** Fan-out de subtasks pra workers e fan-in dos resultados. `orchestrate.spawn` cria worker, `orchestrate.status` reporta estado (idle, working, blocked, done) por worker.

2. **Work Queue com dedup.** Bounded queue. Cada subtask é hasheada; hash repetido retorna o resultado em cache em vez de reexecutar. Backpressure via canal limitado quando a fila enche.

3. **Blackboard compartilhado.** Estado compartilhado entre workers com locking correto (`Arc<RwLock>` ou modelo de ator via canais). Workers leem contexto comum e publicam findings sem corromper o estado de outro worker.

4. **Token Governor.** Budget por agente e budget global, hard caps, tracking de custo acumulado em tempo real. Perto do limite aplica backpressure. Expõe `budget.query`. Contagem de token reconciliada com a fonte oficial quando disponível, aproximada localmente entre reconciliações.

5. **Rate Limiter.** Semáforo contra os limites de API (requests e tokens por janela). Compartilhado entre todos os workers, não por worker.

6. **Aggregator.** Coleta resultados parciais e resolve conflito quando dois workers discordam. Política de resolução configurável (voto, prioridade por fonte, ou recência). Saída é um resultado consolidado com proveniência de qual worker contribuiu o quê.

7. **Replay Log.** Toda chamada de LLM logada (worker, input, output, custo, timestamp). Permite reexecução determinística de um run inteiro pra debug e reproduzibilidade.

## Modelo de dados (esboço)

- `SubTask { id, content_hash, payload }`
- `Worker { id, state, budget_used }`
- `Result { subtask_id, worker_id, payload, cost }`
- `Conflict { subtask_id, candidates }`

## Interfaces

- MCP server com tools: `orchestrate.spawn`, `orchestrate.status`, `blackboard.read`, `blackboard.write`, `budget.query`.
- Crate API equivalente pra linkar direto.

## Stack

Rust, tokio como runtime. Canais: mpsc pra work queue, broadcast pra updates do blackboard. Bounded channels pra backpressure. `tokio::sync::Semaphore` pro rate limiting. `Arc<RwLock>` ou atores pro blackboard. Cliente de LLM injetado via trait, não embutido.

## Non-goals

Não implementa os agentes nem a lógica de cada subtask. Não faz o cliente de LLM, recebe via trait. Não faz verificação de saída, essa é a outra camada, integra mas não duplica.

## Ordem de construção

1. Token Governor e Rate Limiter (são a restrição que tudo respeita).
2. Work Queue com dedup.
3. Scheduler com um worker dummy pra fechar fan-out e fan-in.
4. Blackboard.
5. Aggregator com resolução de conflito.
6. Replay Log.

# Muster

Um core Rust reutilizável para **orquestrar muitos agentes LLM em paralelo** —
exposto como crate linkável e como servidor MCP.

> *muster* — reunir uma força e colocá-la sob comando. É exatamente o trabalho:
> rodar um agente é fácil; coordenar N sem que custo, trabalho redundante, race
> condition e caos de merge de resultado saiam de controle é a parte difícil.
> Com 3 a 6 agentes simultâneos o uso de token não escala linear — explode.

O Muster existe pra **impor budget, deduplicar trabalho e resolver conflito de
resultado de forma determinística e auditável.** Ele *não* implementa os agentes,
nem a lógica de cada subtask, nem o cliente de LLM — o cliente é injetado via
trait. Verificação de saída é outra camada.

🇬🇧 *English version: [README.md](README.md).*

## Premissas duras

- **Classifique antes de guardar.** Todo conteúdo é classificado como
  re-fetchable / durável / reasoning antes da decisão de retenção. Tool output é
  re-fetchable → descarta. Decisão e finding são duráveis → persiste. Reasoning
  não comprime sem perda → persiste verbatim.
- **Nenhuma subtask roda duas vezes.** Dedup por hash do conteúdo é obrigatório.
  Hash repetido retorna o resultado em cache (ou em voo) em vez de reexecutar.
- **Budget é hard constraint, não sugestão.** Quando o cap é atingido, novo
  trabalho sofre backpressure ou é rejeitado — nunca estoura silenciosamente.

## Componentes (na ordem de construção)

| # | Módulo | Tipo | Responsabilidade |
|---|--------|------|------------------|
| 1 | `governor` | `TokenGovernor` | Hard caps por agente + global, tracking em tempo real, reconciliação reserve/commit, backpressure. Sustenta `budget.query`. |
| 2 | `rate_limiter` | `RateLimiter` | Um semáforo compartilhado + limites de requests/tokens por janela, entre todos os workers. |
| 3 | `queue` | `WorkQueue` | Fila limitada, dedup por hash com single-flight + cache de resultado, backpressure. |
| 4 | `scheduler` | `Orchestrator` | Fan-out de subtasks pros workers / fan-in dos resultados. `orchestrate.spawn`, `orchestrate.status`. |
| 5 | `blackboard` | `Blackboard` | Estado compartilhado, `RwLock` + updates por broadcast. `blackboard.read` / `blackboard.write`. |
| 6 | `aggregator` | `Aggregator` | Resolução de conflito (voto / prioridade por fonte / recência) com proveniência. |
| 7 | `replay` | `ReplayLog` | Toda chamada de LLM logada; reexecução determinística via `ReplayClient`. |

O cliente de LLM é injetado pela trait `llm::LlmClient`. O core nunca embute um;
`dummy::EchoClient` é fornecido pra testes, exemplos e pra rodar o servidor MCP
sozinho.

## Contabilidade de token (reserve → commit)

O cap global é um teto de gasto **vitalício**; o cap por worker limita cada
agente individual.

1. Antes da chamada, o worker **reserva** a estimativa local
   (`LlmClient::estimate_tokens`); ela conta contra o cap na hora.
2. Depois da chamada, a reserva é **commitada** com o total autoritativo de
   `TokenUsage` — a fonte oficial reconcilia a aproximação local.
3. Uma reserva descartada sem commit (chamada que falhou/panicou) libera a
   estimativa automaticamente: budget nunca vaza.
4. `reserve()` **espera** (backpressure) só quando a falta é *transitória*
   (outras reservas em voo). Quando a falta é *permanente* (budget vitalício já
   gasto), ele **rejeita** em vez de bloquear pra sempre.

## Uso como crate

```rust
use std::sync::Arc;
use serde_json::json;
use muster::dummy::EchoClient;
use muster::scheduler::{Orchestrator, OrchestratorConfig};

#[tokio::main]
async fn main() {
    let orch = Orchestrator::new(OrchestratorConfig::default(), Arc::new(EchoClient::new()));
    for _ in 0..4 { orch.spawn(); }                       // fan out
    let r = orch.execute(json!({ "prompt": "hello" })).await.unwrap();
    println!("{}", r.payload);                            // fan in (deduplicado)
    println!("{:?}", orch.budget_query());
    orch.shutdown().await;
}
```

Rodar os exemplos incluídos:

```sh
cargo run --example basic               # mínimo ponta a ponta
cargo run --example stress --release    # teste de carga (veja abaixo)
```

## Teste de carga

`examples/stress.rs` dispara 500 submissões (50 distintas, cada uma repetida
10×) entre 12 workers, com budget vitalício apertado e um rate limiter
compartilhado de 4 slots. Um monitor amostra o budget ao vivo pra provar que o
cap nunca é furado. Execução de exemplo:

```
DEDUP
  submitted ............ 500
  reached queue ........ 50 (distinct work)
  collapsed by dedup ... 450 (90.0%)  [in-flight 450 + cached 0]
EXECUTION
  real LLM calls ....... 23
  succeeded ............ 230
  rejected (budget) .... 270
TOKEN ECONOMY
  spent (committed) .... 11615 tokens
  naive w/o dedup ~..... 252500 tokens  => ~95% saved by dedup
BUDGET GUARANTEE
  global cap ........... 12000
  peak observed used ... 11615
  HARD CAP HELD ✓ (peak 11615 <= cap 12000)
BACKPRESSURE
  peak workers Blocked . 9 / 12  (rate limit = 4 concurrent)
```

O dedup colapsou 90% do trabalho; o hard cap se manteve sob carga e então
*rejeitou* a cauda que não cabia no orçamento em vez de estourar; o rate limiter
compartilhado manteve ≤4 chamadas em voo (até 9 workers em backpressure).

## Servidor MCP

`muster-mcp` fala Model Context Protocol via stdio (JSON-RPC 2.0 delimitado por
linha). Implementa `initialize`, `tools/list`, `tools/call`, `ping` e estas
tools:

- `orchestrate.spawn` — cria worker(s)
- `orchestrate.status` — estado por worker (idle/working/blocked/done) + budget
- `blackboard.read` / `blackboard.write` — estado compartilhado
- `budget.query` — budget de token global + por worker
- `orchestrate.submit` / `orchestrate.resolve` *(aditivas)* — empurra trabalho e
  consolida resultados

```sh
cargo build
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"orchestrate.spawn","arguments":{"count":3}}}' \
  '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"orchestrate.submit","arguments":{"payload":{"prompt":"oi"}}}}' \
  | ./target/debug/muster-mcp
```

Pra falar com um modelo real, troque o `EchoClient` em `src/bin/mcp.rs` pela sua
própria implementação de `LlmClient`.

## Stack

Runtime Tokio. Work queue limitada, `broadcast` pros updates do blackboard,
canais limitados pra backpressure, `tokio::sync::Semaphore` pro rate limiting,
`Arc<RwLock>` pro blackboard. Hash de conteúdo via SHA-256.

## Testes

```sh
cargo test                    # 36 testes unitários + 7 de integração
cargo clippy --all-targets    # limpo
```

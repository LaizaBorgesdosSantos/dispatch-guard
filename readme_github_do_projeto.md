# 🛵 iFood Dispatch Guard & AI Resolution Copilot

> Motor autônomo de triagem, decisão e mitigação de incidentes de entrega em tempo real desenvolvido com foco em arquitetura para o ecossistema **iFood**.

![Python Version](https://img.shields.io/badge/python-3.10%2B-blue)
![Framework](https://img.shields.io/badge/Framework-LangChain%20%7C%20FastAPI%20%7C%20Streamlit-red)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 📌 Visão Geral do Problema & Solução

No ecossistema de *food delivery*, incidentes na última milha (como atrasos por intempéries, falhas de GPS do entregador ou desvios de rota) impactam diretamente a satisfação do cliente ($NPS$) e elevam os custos operacionais com atendimento manual ($COST/ticket$).

O **iFood Dispatch Guard** é uma solução de **AI Builder / Agentic AI** que:
1. Ingere eventos de incidentes em tempo real (atrasos calculados via GPS + mensagens dos clientes).
2. Recupera dinamicamente as políticas de reembolso e mitigação vigentes via **RAG (Retrieval-Augmented Generation)**.
3. Executa a tomada de decisão com garantia de formato através de **Structured Outputs (Pydantic)**.
4. Aplica um mecanismo rigoroso de **Human-in-the-Loop (HITL)** quando a pontuação de confiança da IA fica abaixo do limiar de segurança ($0.85$).

---

## 🏗️ Arquitetura da Solução

```mermaid
flowchart TD
    A[Event Webhook / App do Cliente] -->|IncidentEvent Pydantic Schema| B(Engine de Ingestão)
    B --> C{RAG Vector Store}
    C -->|Recupera Termos & Políticas| D[LangChain Agent Engine]
    D -->|Executa LLM com Structured Output| E(Pydantic AgentDecision)
    
    E --> F{Confiança >= 0.85?}
    F -->|Sim| G[Executa Ação Automática / Sugere ao Operador]
    F -->|Não| H[Escalona para Suporte Humano - HITL]
    
    G --> I[Atualização via API / Mensagem ao Cliente]
    H --> I
```

---

## 🛠️ Tech Stack & Decisões Técnicas

* **Linguagem & Core:** Python 3.10+
* **Orquestração de IA:** LangChain Core, OpenAI GPT-4o-mini
* **Validação de Esquema & Tipagem:** Pydantic v2 (garantia de *zero alucinação de formato*)
* **Busca Semântica (RAG):** InMemoryVectorStore / OpenAI Embeddings
* **Interface & Prototipagem:** Streamlit

---

## 🚀 Como Executar o Projeto Localmente

### Pré-requisitos
* Python 3.10 ou superior
* Chave de API da OpenAI (`OPENAI_API_KEY`)

### Passo a Passo

1. **Clone o repositório:**
```bash
git clone https://github.com/seu-usuario/ifood-dispatch-guard.git
cd ifood-dispatch-guard
```

2. **Crie e ative um ambiente virtual:**
```bash
python -m venv venv
# No Linux/macOS:
source venv/bin/activate
# No Windows:
venv\Scripts\activate
```

3. **Instale as dependências:**
```bash
pip install streamlit langchain langchain-openai pydantic
```

4. **Execute a aplicação Streamlit:**
```bash
streamlit run app.py
```

5. Abra o navegador no endereço exibido (geralmente `http://localhost:8501`) e insira sua `OpenAI API Key` na barra lateral.

---

## 📊 Estrutura de Saída Estruturada (`AgentDecision`)

Toda decisão gerada pela IA respeita o contrato estrito definido abaixo:

```json
{
  "confidence_score": 0.92,
  "suggested_action": "EMIT_VOUCHER",
  "voucher_value_brl": 11.77,
  "customer_reply_text": "Pedimos desculpas pelo atraso! Já estamos acompanhando seu pedido para garantir que chegue o mais rápido possível. Emissão de cupom realizada com sucesso.",
  "policy_citation": "POL-001: Atraso leve na entrega (10 a 25 min) com emissão de cupom compensatório de até 15%.",
  "risk_level": "BAIXO"
}
```

---

## 📄 Licença

Este projeto é disponibilizado sob a licença [MIT](LICENSE).
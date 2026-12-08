import os
import json
from typing import Optional, Literal, List
import streamlit as st
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

# -----------------------------------------------------------------------------
# 1. Esquemas de Dados Pydantic (Structured Output & API Binding)
# -----------------------------------------------------------------------------
class IncidentEvent(BaseModel):
    order_id: str = Field(..., description="ID único do pedido no iFood")
    customer_id: str = Field(..., description="ID único do cliente")
    customer_message: str = Field(..., description="Mensagem de reclamação enviada pelo cliente")
    estimated_delay_minutes: int = Field(..., description="Atraso estimado calculado pelo GPS/logística em minutos")
    order_value_brl: float = Field(..., description="Valor total do pedido em Reais")
    order_status: Literal["PREPARING", "DISPATCHED", "DELIVERED"] = Field(..., description="Status atual do pedido")

class AgentDecision(BaseModel):
    confidence_score: float = Field(..., description="Nível de confiança da IA na tomada de decisão (0.0 a 1.0)")
    suggested_action: Literal["EMIT_VOUCHER", "REASSIGN_DRIVER", "ESCALATE_HUMAN", "REFUND_ORDER", "INFORM_STATUS"] = Field(
        ..., description="Ação recomendada para resolução do incidente"
    )
    voucher_value_brl: Optional[float] = Field(None, description="Valor do cupom de desconto em BRL, caso a ação exija")
    customer_reply_text: str = Field(..., description="Mensagem personalizada humanizada pronta para ser enviada ao cliente")
    policy_citation: str = Field(..., description="Citação direta ou resumo da política interna que justifica a decisão")
    risk_level: Literal["BAIXO", "MÉDIO", "ALTO"] = Field(..., description="Nível de risco operacional da decisão")

# -----------------------------------------------------------------------------
# 2. Base de Conhecimento Interna (Termos e Políticas iFood para RAG)
# -----------------------------------------------------------------------------
POLICIES_DATA = [
    {
        "id": "POL-001",
        "title": "Atraso Leve na Entrega (10 a 25 minutos)",
        "text": "Para atrasos confirmados entre 10 e 25 minutos onde o pedido já está em rota (DISPATCHED), o agente deve priorizar acalmar o cliente e emitir um cupom de cortesia correspondente a até 15% do valor total do pedido. Ação recomendada: EMIT_VOUCHER."
    },
    {
        "id": "POL-002",
        "title": "Atraso Crítico (> 45 minutos)",
        "text": "Pedidos com atraso superior a 45 minutos dão ao cliente o direito imediato ao cancelamento com reembolso total ou ao recebimento de voucher compensatório de 50% do valor caso opte por esperar. Ação recomendada: REFUND_ORDER ou EMIT_VOUCHER."
    },
    {
        "id": "POL-003",
        "title": "Problemas Logísticos e Troca de Entregador",
        "text": "Se o entregador estiver parado no mesmo ponto por mais de 20 minutos sem atualização de GPS ou em caso de avaria no veículo, deve-se acionar imediatamente a reatribuição de entregador parceiro. Ação recomendada: REASSIGN_DRIVER."
    },
    {
        "id": "POL-004",
        "title": "Mensagens Ambíguas ou Clientes Indignados / Fraude",
        "text": "Casos com linguagem abusiva, suspeita de fraude contumaz ou mensagens onde não seja possível extrair o problema real com clareza devem ser escalados para atendimento humano. Ação recomendada: ESCALATE_HUMAN."
    }
]

@st.cache_resource
def get_vector_store(openai_api_key: str):
    embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
    docs = [
        Document(page_content=item["text"], metadata={"id": item["id"], "title": item["title"]})
        for item in POLICIES_DATA
    ]
    vector_store = InMemoryVectorStore.from_documents(docs, embeddings)
    return vector_store

# -----------------------------------------------------------------------------
# 3. Motor do Agente de Resolução (RAG + Structured LLM + Fallback)
# -----------------------------------------------------------------------------
def run_incident_agent(event: IncidentEvent, api_key: str) -> AgentDecision:
    # 1. Recuperar contexto de política (RAG)
    vector_store = get_vector_store(api_key)
    retrieved_docs = vector_store.similarity_search(event.customer_message, k=2)
    policy_context = "\n\n".join([f"[{d.metadata['title']}]: {d.page_content}" for d in retrieved_docs])
    
    # 2. Configurar LLM Estruturado
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1, api_key=api_key)
    structured_llm = llm.with_structured_output(AgentDecision)

    system_prompt = """
    Você é o copiloto especialista em resolução de incidentes logísticos e suporte do iFood.
    Sua missão é analisar chamados de incidentes em tempo real e decidir a melhor ação com base nas diretrizes operacionais.

    REGRAS DE POLÍTICA CONSULTADAS:
    {policy_context}

    DIRETRIZES DE DECISÃO:
    1. Responda em tom cortês, empático, ágil e mantendo a identidade visual/verbal da marca iFood.
    2. Sempre fundamentar a resposta na citação da política adequada.
    3. Se o score de confiança técnica for inferior a 0.85 ou o caso for complexo/dúbio, force a ação ESCALATE_HUMAN.
    """

    user_prompt = f"""
    DADOS DO INCIDENTE:
    - ID do Pedido: {event.order_id}
    - Status do Pedido: {event.order_status}
    - Atraso Estimado (GPS): {event.estimated_delay_minutes} minutos
    - Valor do Pedido: R$ {event.order_value_brl:.2f}
    - Mensagem do Cliente: "{event.customer_message}"
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", user_prompt)
    ])

    chain = prompt | structured_llm
    decision: AgentDecision = chain.invoke({
        "policy_context": policy_context,
    })

    # Regra de Segurança / Fallback Determinístico (Human-in-the-Loop Threshold)
    if decision.confidence_score < 0.85 and decision.suggested_action != "ESCALATE_HUMAN":
        decision.suggested_action = "ESCALATE_HUMAN"
        decision.risk_level = "ALTO"
        decision.policy_citation = "Segurança Operacional: Confiança do modelo abaixo do limite de tolerância (0.85)."

    return decision

# -----------------------------------------------------------------------------
# 4. Interface Gráfica (Streamlit Dashboard)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="iFood Dispatch Guard — AI Incident Resolution",
    page_icon="🛵",
    layout="wide"
)

st.title("🛵 iFood Dispatch Guard")
st.caption("Sistema Inteligente de Resolução Autônoma de Incidentes & Copiloto para Atendimento")

# Sidebar - Configuração de API Key
with st.sidebar:
    st.header("⚙️ Configurações")
    api_key = st.text_input("OpenAI API Key", type="password", help="Insira sua chave para executar a orquestração dos agentes.")
    st.markdown("---")
    st.markdown("### 📌 Sobre o Projeto")
    st.write(
        "Aplicação desenvolvida para demonstrar competências de **AI Builder** no ecossistema iFood: "
        "RAG Híbrido, LLM Structured Outputs (Pydantic), Guardrails de Segurança e Human-in-the-Loop."
    )

if not api_key:
    st.warning("⚠️ Insira sua OpenAI API Key na barra lateral esquerda para iniciar a aplicação.")
    st.stop()

# Layout Principal
col_left, col_right = st.columns([1, 1.2])

with col_left:
    st.subheader("📥 Entrada do Evento de Incidente")
    st.info("Simule uma reclamação vinda do App do Cliente ou do webhook de logística.")
    
    with st.form("incident_form"):
        order_id = st.text_input("ID do Pedido", value="ORD-8942-X")
        customer_id = st.text_input("ID do Cliente", value="CUST-3042")
        order_status = st.selectbox("Status Atual do Pedido", ["PREPARING", "DISPATCHED", "DELIVERED"], index=1)
        order_value = st.number_input("Valor do Pedido (R$)", min_value=10.0, max_value=500.0, value=78.50, step=5.0)
        estimated_delay = st.slider("Atraso Estimado via GPS (minutos)", min_value=0, max_value=90, value=22)
        
        customer_message = st.text_area(
            "Mensagem do Cliente", 
            value="Já se passaram mais de 20 minutos do horário previsto e o entregador não sai do lugar! Comida vai chegar fria."
        )
        
        submit_btn = st.form_submit_button("🚀 Processar Incidente com Copiloto IA", use_container_width=True)

with col_right:
    st.subheader("🎯 Resposta Estruturada & Decisão do Agente")
    
    if submit_btn:
        event = IncidentEvent(
            order_id=order_id,
            customer_id=customer_id,
            customer_message=customer_message,
            estimated_delay_minutes=estimated_delay,
            order_value_brl=order_value,
            order_status=order_status
        )
        
        with st.spinner("Consultando políticas no RAG e calculando melhor decisão..."):
            try:
                decision = run_incident_agent(event, api_key)
                
                # Exibição de Métricas
                m1, m2, m3 = st.columns(3)
                m1.metric("Confiança da IA", f"{decision.confidence_score * 100:.1f}%")
                m2.metric("Ação Sugerida", decision.suggested_action)
                m3.metric("Nível de Risco", decision.risk_level)
                
                st.markdown("---")
                
                # Detalhes da Decisão
                if decision.suggested_action == "ESCALATE_HUMAN":
                    st.error("🚨 **Ação:** Escalonar para Atendimento Humano (HITL)")
                elif decision.suggested_action == "EMIT_VOUCHER":
                    st.warning(f"🎁 **Cupom Sugerido:** R$ {decision.voucher_value_brl:.2f}" if decision.voucher_value_brl else "🎁 **Emitir Cupom de Cortesia**")
                else:
                    st.success(f"✅ **Ação:** {decision.suggested_action}")
                
                st.markdown("#### 💬 Resposta Gerada para o Cliente")
                st.chat_message("assistant").write(decision.customer_reply_text)
                
                st.markdown("#### 📜 Embasamento por Política Interna")
                st.caption(decision.policy_citation)
                
                # Ações Finais
                st.markdown("---")
                c_act1, c_act2 = st.columns(2)
                if c_act1.button("✅ Aprovar e Executar Ação Automatizada", use_container_width=True):
                    st.toast("Ação enviada com sucesso para a fila de execução dos microsserviços!", icon="🚀")
                if c_act2.button("✏️ Editar Resposta / Assumir Chamado", use_container_width=True):
                    st.toast("Chamado transferido para a sua mesa de atendimento.", icon="👤")
                    
            except Exception as e:
                st.error(f"Erro ao processar incidente: {str(e)}")
    else:
        st.info("Preencha os dados do formulário ao lado e clique em **Processar Incidente** para visualizar o fluxo de tomada de decisão.")
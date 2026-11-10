from agno.agent import Agent
from agno.models.openai import OpenAIChat
from fundamental_tools import TrackedYFinanceTools
from config import OPENAI_API_KEY
from instructions.fundamental_instructions import FUNDAMENTAL_INSTRUCTIONS

# --- Fundamental Analyst Agent ---

model = OpenAIChat(id="gpt-4.1", temperature=0.4, api_key=OPENAI_API_KEY)

# This agent acts as a fundamental analyst, providing insights based on company financials, news, and other relevant data. It can analyze a stock's fundamentals to determine its intrinsic value and growth potential.
fundamental_analyst_agent = Agent(
    name="Fundamental Analyst",
    role="Expert in financial ratios, earnings reports, and market sentiment.",
    model=model,
    # Tracked: records per ticker whether real data came back, so pm_agent can refuse
    # a score the model wrote without data (Yahoo outage, or tools never called).
    tools=[TrackedYFinanceTools()],
    instructions=FUNDAMENTAL_INSTRUCTIONS,
    markdown=True
)

if __name__ == "__main__":
    fundamental_analyst_agent.print_response("Analyze the fundamentals for ANET and B (Barrick Mining Gold Corp) and provide recent news headlines and analyst recommendations", stream=True)
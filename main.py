from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.messages import ToolMessage
from langchain.messages import HumanMessage
from pydantic import BaseModel,Field
from typing import Optional
from langchain_core.prompts import PromptTemplate 
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import JsonOutputParser


load_dotenv()
#--------------------------------------------------------------------------
orders = {
    1024: "Shipped",
    1025: "Processing",
    1026: "Delivered"
}

delivery_dates = {
    1024: "December 10, 2026",
    1025: "December 12, 2026",
    1026: "December 9, 2026"
}

#-------------------------------------------------------------------------------------------

# --order status--
@tool
def get_order_status(order_id:int):
    """Get the current status of a customer order using its order ID"""
    return orders.get(order_id, 'order not found')

# --delivery date--
@tool
def get_delivery_date(order_id :int):
    """get the delivery date of the order using the order ID"""
    return delivery_dates.get(order_id , 'date not found')

#----------------------------------------------------------------------------------------

#creating a schema for structured output:

class OrderDetails(BaseModel):
    order_status : str
    delivery_date: Optional[str] = None
    
#----------------------------------------------------------------------------------------
user_query = 'Tell me the status and delivery date of order 1025.?'

model = ChatGoogleGenerativeAI(
    model ='gemini-3.5-flash-lite',
    temperature = 0
)
#--chatpromttemplate---
chat_prompt = ChatPromptTemplate.from_messages([
    ('system',"you are a ecommerce customer-support assistant. never invent order information."),
    ("human","{question}")
])
#------------------------------
"""chain = chat_prompt | model

response = chain.invoke({
    "question":"what is the status of order 1025?"
})

print(response.text)"""
#-----------------------------------------
"""parser = StrOutputParser()

chain = chat_prompt | model | parser 

response = chain.invoke(
    {
        "question":"what is the status of order 1025?"
    }
)
print(response)"""

#----------------------------------------------------------------
parser = JsonOutputParser()
json_prompt = ChatPromptTemplate([
    ("system", "return the response as JSON with order_status and deliver_date fields Do not invent factual order information."),
    ("human","{question}")
])

chain  = json_prompt | model | parser
response = chain.invoke({
    "question":"Give me the status and delivery date of order 1025"
})

print(response)

"""
#prompt template----
prompt = PromptTemplate.from_template(
    "you are an e-commerce customer-support agent assistanat." 
    "answer the customer questions politely:{question}"
)

chain = prompt | model

response = chain.invoke({
    "question":"what is the status of order 1025?"
})

print(response.content)
"""
#--------------------------------------------------------------

structured_model = model.with_structured_output(OrderDetails)
#----

messages = [HumanMessage(content=user_query)] 

#----
#tool binding
model_with_tools = model.bind_tools([get_delivery_date,get_order_status])

#---
#communicating with model and getting the response.
response = model_with_tools.invoke(messages)

print(response)
messages.append(response)
print(response.tool_calls)
#-----------------------------------------------------------------------------


status_result = 'unavailale'
date_result = 'unavailabe'

iteration = 0
max_iteration = 5

while response.tool_calls and iteration < max_iteration:
    iteration+=1

    tool_messages = []

    for tool_call in response.tool_calls:
        try:
            if tool_call['name'] == 'get_order_status':
                result = get_order_status.invoke(tool_call['args']) 
                status_result = result

            elif tool_call['name'] == 'get_delivery_date':
                result = get_delivery_date.invoke(tool_call['args'])
                date_result = result

        except Exception as e:
            result = {'error':str(e)}


            
        tool_message = ToolMessage(
            content= str(result),
            tool_call_id = tool_call['id']
            )
        
        tool_messages.append(tool_message)
  

    messages.extend(tool_messages)

    response = model_with_tools.invoke(messages)
    messages.append(response)   

print(response.text)


order_details = OrderDetails(
        order_status=status_result,
        delivery_date=date_result
    )

print(order_details)





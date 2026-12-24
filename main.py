from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.messages import ToolMessage
from langchain.messages import HumanMessage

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
    raise Exception("Database connection failed")




# --delivery date--
@tool
def get_delivery_date(order_id :int):
    """get the delivery date of the order using the order ID"""
    return delivery_dates.get(order_id , 'date not found')


#----------------------------------------------------------------------------------------

    
user_query = 'Tell me the status and delivery date of order 1025.?'


# 1--Gemini receives the customer's questions---
model = ChatGoogleGenerativeAI(
    model ='gemini-3.5-flash-lite',
    temperature = 0
)

messages = [HumanMessage(content=user_query)] 

#tool binding
model_with_tools = model.bind_tools([get_delivery_date,get_order_status])

#communicating with model and getting the response.
response = model_with_tools.invoke(messages)
messages.append(response)

print(response)
print(response.tool_calls)
#-----------------------------------------------------------------------------

iteration = 0
max_iteration = 5

while response.tool_calls and iteration < max_iteration:
    iteration+=1

    tool_messages = []
    
    for tool_call in response.tool_calls:
        try:
            if tool_call['name'] == 'get_order_status':
                result = get_order_status.invoke(tool_call['args']) 
            elif tool_call['name'] == 'get_delivery_date':
                result = get_delivery_date.invoke(tool_call['args'])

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


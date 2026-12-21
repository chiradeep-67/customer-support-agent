from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client()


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


# --order status--
def get_order_status(order_id):
    return orders.get(order_id,'order not found')


# --delivery date--
def get_delivery_date(order_id):
    return delivery_dates.get(order_id , 'date not found')

print(get_order_status(1024))
print(get_order_status(9999))

print(get_delivery_date(1024))
print(get_delivery_date(1980))


#---Requesting a function call -1---

get_order_status_tool = types.Tool(
    function_declarations = [
        types.FunctionDeclaration(
            name = 'get_order_status',
            description='Get the current status of a customer order using its order ID.',
            parameters={
                'type':'OBJECT',
                'properties':{
                    'order_id':{
                        'type':'INTEGER',
                        'description':"the customer's order ID"

                    }
                },
                "required":['order_id']
            }
        )
    ]
)

#--Requesting a function call -2---

get_delivery_date_tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name = 'get_delivery_date',
            description = 'Get the delivery date using the order id',
            parameters ={
                'type':'OBJECT',
                'properties':{
                    'order_id':{
                        'type':'INTEGER',
                        'description':"the customer's order id"

                    }
                },
                'required':['order_id']
            }
        )
    ]
)

# ---Store the customer's original question---
user_query = "what is the order status of oderID:1024 ?"

# ---Executing the Request---

# 1--Gemini receives the customer's questions---

response = client.models.generate_content(
    model = 'gemini-3.5-flash-lite',
    contents = user_query,
    config = types.GenerateContentConfig(
        tools=[get_order_status_tool,
               get_delivery_date_tool]
    )
)

print(response.function_calls)

# 2--python program reads the request and executed the tool it is called function execution----


#---for iteration---
iteration = 0
max_iterations = 5

while iteration < max_iterations:
    iteration +=1 

    if response.function_calls:

        function_response_part = []

        for function_call in response.function_calls:   

            try:
                if function_call.name == 'get_order_status':
                    result = get_order_status(**function_call.args)
                    print('Tool result:',result)

                elif function_call.name == 'get_delivery_date':
                    result = get_delivery_date(**function_call.args)
                    print('Tool result:',result)

                else:
                    result = {'error':'unknown function requested'}

            except Exception as e:
                result = {'error':str(e)}

# 3--packing the response and sending result back to gemini----
            function_response = types.Part.from_function_response(
                    name = function_call.name,
                    response = {'result':result}
            )

            function_response_part.append(function_response)
            

# 4--2nd time calling gemini to create a client ready response----
        response = client.models.generate_content(
                model='gemini-3.5-flash-lite',
                contents=[
                    user_query,
                    response.candidates[0].content,
                    types.Content(

                        role='user',
                        parts=function_response_part
                )    
            ],
            config = types.GenerateContentConfig(
            tools = [get_order_status_tool , get_delivery_date_tool]
            )
        )
            
    else:
        print('customer-facing answer:',response.text)
        break
else:
    print('agent stopped : maximum iteration reached.')  

 




from ecmwf.datastores import Client

try:
    print("Connecting to CDS API...")

    client = Client()

    print("Connected successfully!")

except Exception as e:
    print("Connection failed:")
    print(e)
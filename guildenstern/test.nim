import streamserver
proc handleRequest(http: Http) {.flow.} = http.reply "hello world"
startStreamServer(8080, handleRequest)
waitForShutDown()

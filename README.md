# GuildenStern

Modular multithreading CPS-based HTTP/1.1 + WebSocket servers for Nim 2.2+ and Linux 5.19+.

## User Guide

https://olliniinivaara.github.io/GuildenStern/index.html

## Hello world

```nim
import streamserver
proc handleRequest(http: Http) {.flow.} = http.reply "hello world"
startStreamServer(8080, handleRequest)
waitForShutdown()
```
## Release notes, 10.0.0 (2026-12-20)
- this is a major rewrite with streamserver and wsserver replacing and deprecating all previous servers
- due to io_uring, only Linux is supported from now on
- new user guide available
- migration guide in user guide, old servers still work as usual, so transfer is smooth

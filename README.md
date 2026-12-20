$\color{Orange}\Large{\textbf{Alpha version of Guildenstern 10 is available at version10 branch.}}$

$\color{Orange}\Large{\textbf{Please checkout and test.}}$

$\color{Orange}\textbf{(user guide at docs/html folder)}$

# GuildenStern

Modular multithreading CPS-based HTTP/1.1 + WebSocket servers for Nim 2.0+ and Linux 5.19+.

## Documentation

https://olliniinivaara.github.io/GuildenStern/theindex.html

## Hello world

```nim
import streamserver
proc handleRequest(http: Http) {.flow.} = http.reply "hello world"
startStreamServer(8080, handleRequest)
waitForShutdown()
```
## Release notes, 10.0.0-alpha (2026-12-13)
- this is a major rewrite with streamserver and wsserver replacing and deprecating all previous servers
- due to io_uring, only Linux is supported from now on
- feedback and bug reports welcome
- stable 10 release coming later

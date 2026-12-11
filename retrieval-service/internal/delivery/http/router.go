package http

import (
	"net/http"
)

func NewRouter(handler *Handler) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", Health)
	mux.HandleFunc("GET /v1/capabilities", handler.Capabilities)
	mux.HandleFunc("POST /v1/search", handler.Search)
	mux.HandleFunc("POST /v1/answer", handler.Answer)
	return mux
}

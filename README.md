app.logger.info(
                    "RAG retrieval completed for %s: %s chunks, mode=%s",
                    symbol,
                    len(rag_evidence.get("chunks", [])),
                    rag_evidence.get("retrieval_mode")
                )
# API rate limits and error 429
The API allows 100 requests per minute on Pro and 1,000 requests per minute on Business.
When you exceed the limit the API returns HTTP 429 with a Retry-After header giving the seconds to wait.
Back off and retry after that delay, use exponential backoff, and batch requests where possible. Rate limits are applied per API token.

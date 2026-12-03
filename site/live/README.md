# Live kernels

`dewml-live` serves dewml.dev's live kernels at live.dewml.dev: its pool, snapshot registry, preparer and model hosts are its own Durable Objects. There is no hosted preview (dewml-live-preview and preview.dewml.dev were retired on 2026-12-02, the owner's choice).

It keeps no model host warm while no one asks (`MIN_HOSTS` 0; the owner's choice, 2026-12-02: two idle hosts cost about $159 of memory a month, against a visitor's cold start). A warm asks its pool for one for `WARM_SECONDS` (`ModelPool.want`): the operator's, and a visitor's request that finds no warm host. So a deploy warms its pool before the site's cells are checked:

    (cd site && node live/deploy.mjs <commit> -- --secrets-file <secrets>)   # POST /v1/operator/warm
    gh workflow run site.yml -f run_cells=https://dewml.dev

and a host nobody uses retires ten minutes after its want ends.

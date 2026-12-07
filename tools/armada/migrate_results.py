"""Copy a Dew cache Worker namespace directly to its file-backed replacement.

Run on a Lambda machine mounting the destination, never on the PC. The
source's read-only token is read from stdin. Each verified key retains both
its source entity tag and destination generation; resuming never overwrites
an independent writer. After stopping all source writers, run once more;
only a final, complete pass with no changed source objects qualifies cutover.
Nothing is deleted at either end.
"""
import concurrent.futures
import contextlib
import hashlib
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def request(url, token, etag=None):
    headers={'Authorization':'Bearer '+token,'Accept-Encoding':'identity','User-Agent':'dew-ci-store-migration/1'}
    if etag is not None:headers['If-Match']=etag
    return urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=120)


def pages(source, token, prefix, cursor):
    while True:
        query={'list':prefix,'detail':'1'}
        if cursor:query['cursor']=cursor
        with request(source+'/?'+urllib.parse.urlencode(query),token) as body:page=json.load(body)
        yield [{**item,'key':prefix+item['key']} for item in page['objects']],page['cursor']
        cursor=page['cursor']
        if not cursor:return


def copy(source, token, store, item, previous):
    key,size,etag=item['key'],item['size'],item['etag']
    with store.request('HEAD',key) as current:
        dest_tag=current.headers.get('ETag') if current.status==200 else None
        if previous and (previous[0],previous[1])==(etag,dest_tag) and int(current.headers['Content-Length'])==size:
            return (key,etag,dest_tag,previous[2],size)
    try:
        with request(source+'/'+urllib.parse.quote(key,safe='/'),token,etag) as reader:
            value=reader.read(size+1)
            if len(value)!=size:raise OSError(f'{key}: listed {size} bytes but source gave {len(value)}')
    except urllib.error.HTTPError as error:
        if error.code in (404,412):return None  # this pass cannot certify a moving source
        raise
    checksum=hashlib.sha256(value).hexdigest()
    if dest_tag is None or (previous and previous[1]==dest_tag):
        condition={'If-None-Match':'*'} if dest_tag is None else {'If-Match':dest_tag}
        with store.request('PUT',key,headers=condition,body=value):pass
    del value
    with store.request('GET',key) as checked:
        if checked.status!=200 or checked.body is None:raise OSError(f'{key}: missing after copy')
        if int(checked.headers['Content-Length'])!=size or hashlib.sha256(checked.body.whole()).hexdigest()!=checksum:
            raise OSError(f'{key}: destination differs; refusing to overwrite another writer')
        return key,etag,checked.headers['ETag'],checksum,size


@contextlib.contextmanager
def _write_tx(db):
    """Run one IMMEDIATE SQLite write transaction so concurrent opens serialize before reading ownership."""
    started = not db.in_transaction
    if started:
        db.execute('BEGIN IMMEDIATE')
    try:
        yield
    except BaseException:
        if started and db.in_transaction:
            db.rollback()
        raise
    else:
        if started and db.in_transaction:
            db.commit()


def _claim_progress(db, source, prefix, destination):
    """Atomically initialize, claim, or validate immutable (source, prefix, destination) ownership."""
    with _write_tx(db):
        db.execute(
            'CREATE TABLE IF NOT EXISTS receipt'
            '(key TEXT PRIMARY KEY,source TEXT,generation TEXT,sha TEXT,bytes INTEGER,pass INTEGER)'
        )
        db.execute(
            'CREATE TABLE IF NOT EXISTS progress'
            '(id INTEGER PRIMARY KEY CHECK (id = 1),source TEXT NOT NULL,prefix TEXT NOT NULL,'
            'destination TEXT NOT NULL,pass INTEGER NOT NULL,cursor TEXT,unstable INTEGER NOT NULL)'
        )
        cols = {row[1] for row in db.execute('PRAGMA table_info(progress)').fetchall()}
        if 'destination' not in cols:
            if (db.execute('SELECT 1 FROM progress LIMIT 1').fetchone() is not None
                    or db.execute('SELECT 1 FROM receipt LIMIT 1').fetchone() is not None):
                raise ValueError('migration receipt is not bound to a destination store')
            db.execute('ALTER TABLE progress ADD COLUMN destination TEXT')
        progress = db.execute(
            'SELECT source,prefix,destination,pass,cursor,unstable FROM progress WHERE id=1'
        ).fetchone()
        if progress is None:
            if db.execute('SELECT 1 FROM receipt LIMIT 1').fetchone() is not None:
                raise ValueError('migration receipt holds rows without destination ownership')
            db.execute(
                'INSERT INTO progress(id,source,prefix,destination,pass,cursor,unstable) '
                'VALUES(1,?,?,?,?,?,?)',
                (source, prefix, destination, 1, '', 0),
            )
            return 1, None, 0
        if tuple(progress[:3]) != (source, prefix, destination):
            raise ValueError('a different source or destination owns this migration receipt')
        if progress[4] is not None:
            return progress[3], progress[4], progress[5]
        iteration = progress[3] + 1
        updated = db.execute(
            'UPDATE progress SET pass=?,cursor=?,unstable=? '
            'WHERE id=1 AND source=? AND prefix=? AND destination=?',
            (iteration, '', 0, source, prefix, destination),
        )
        if updated.rowcount != 1:
            raise ValueError('a different source or destination owns this migration receipt')
        return iteration, None, 0


def migrate(db, source, token, store, prefix='', *, until=None):
    destination = store.identity()
    iteration, cursor, unstable = _claim_progress(db, source, prefix, destination)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for page, next_cursor in pages(source, token, prefix, cursor):
            futures = [
                pool.submit(
                    copy, source, token, store, obj,
                    db.execute('SELECT source,generation,sha FROM receipt WHERE key=?',
                               (obj['key'],)).fetchone(),
                )
                for obj in page
            ]
            # Each completed object gets a receipt even if this task's wall cap
            # expires part-way through a very large page. The cursor advances only
            # after every object on the page has been classified.
            for f in futures:
                record = f.result()
                if record is None:
                    unstable += 1
                else:
                    with _write_tx(db):
                        db.execute('INSERT OR REPLACE INTO receipt VALUES(?,?,?,?,?,?)',
                                   (*record, iteration))
            with _write_tx(db):
                updated = db.execute(
                    'UPDATE progress SET pass=?,cursor=?,unstable=? '
                    'WHERE id=1 AND source=? AND prefix=? AND destination=?',
                    (iteration, next_cursor, unstable, source, prefix, destination),
                )
                if updated.rowcount != 1:
                    raise ValueError('a different source or destination owns this migration receipt')
            if until is not None and next_cursor and time.monotonic() >= until:
                break
    keys, bytes_ = db.execute(
        'SELECT count(*),coalesce(sum(bytes),0) FROM receipt WHERE pass=?', (iteration,)
    ).fetchone()
    print(f'{source}/{prefix}: pass {iteration}: {keys} verified keys, {bytes_} bytes, '
          f'{unstable} changed during copy', flush=True)
    return keys, bytes_, unstable


def main(argv):
    if len(argv)!=3:raise SystemExit('usage: python -m tools.armada.migrate_results SOURCE_URL SHARED_DIRECTORY RECEIPT.sqlite < read.token')
    url,directory,record=argv
    from .r2 import FileStore
    store=FileStore(Path(directory).resolve()); token=sys.stdin.readline().strip()
    if not token:raise ValueError('source read token is empty')
    with sqlite3.connect(record,timeout=60) as db:
        _,_,unstable=migrate(db,url.rstrip('/'),token,store)
    return int(bool(unstable))


if __name__=='__main__':sys.exit(main(sys.argv[1:]))

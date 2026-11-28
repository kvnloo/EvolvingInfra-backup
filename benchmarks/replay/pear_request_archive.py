"""Capture the actual wire IDs, image identities and returned IDs for single-worker replay."""
from array import array
import atexit
from contextvars import ContextVar
from hashlib import sha256
import json
import logging
from queue import SimpleQueue
import sys
from threading import Thread


class RequestArchive:
    def __init__(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.queue = SimpleQueue()
        self.worker = Thread(target=self._write, daemon=True, name="PEAR request archive")
        self.worker.start()
        self.closed = False

    def submit(self, kind, rid, tokens, **metadata):
        if rid is not None and tokens is not None:
            self.queue.put((kind, rid, tokens, metadata))

    def _write(self):
        segment = 0
        file = None
        try:
            with (self.directory / 'index.jsonl').open('x', buffering=1) as index:
                while (item := self.queue.get()) is not None:
                    kind, rid, tokens, meta = item
                    encoded = array('I', tokens)
                    if encoded.itemsize != 4:
                        raise ValueError('Expected four-byte unsigned tokens')
                    if sys.byteorder != 'little':
                        encoded.byteswap()
                    if file is None or file.tell() >= 8 * 1024 * 1024:
                        if file is not None:
                            file.close()
                        segment += 1
                        file = (self.directory / f'ids-{segment:04d}.bin').open('xb', buffering=0)
                    offset = file.tell()
                    data = memoryview(encoded).cast('B')
                    if file.write(data) != len(data):
                        raise OSError('Incomplete write of token IDs')
                    index.write(json.dumps(dict(kind=kind, rid=rid, segment=segment, offset=offset,
                        count=len(encoded), sha256=sha256(data).hexdigest(), **meta),separators=(',',':'))+'\n')
        except Exception:
            logging.exception('PEAR request archive stopped')
        finally:
            if file is not None:
                file.close()

    def close(self):
        if not self.closed:
            self.closed = True
            self.queue.put(None)
            self.worker.join()


def install(client, directory):
    archive = RequestArchive(directory)
    image_context = ContextVar('pear_request_archive_images', default=None)
    prepare = client._prepare_replay_images
    generate = client._execute_with_migration

    async def images(trace, event, prompt, images=None):
        result = await prepare(trace, event, prompt, images)
        sources = event.recorded_image_data or []
        info = [{'source': None if s.startswith('data:') else s,
                 'sha256': images._loaded[s][1]['sha256']} for s in sources] if images is not None else []
        image_context.set(dict(trace_id=trace.trace_id, root=trace.metadata.get('image_root','.'),
                               copy=images.copy if images is not None else 0, images=info))
        return result

    async def capture(self, prompt, max_tokens, **kwargs):
        rid = kwargs.get('rid')
        if isinstance(prompt, list):
            archive.submit('input',rid,prompt,images=image_context.get(),max_new_tokens=max_tokens)
        outcome = await generate(self,prompt,max_tokens,**kwargs)
        archive.submit('output',rid,outcome.generated_token_ids)
        return outcome

    client._prepare_replay_images = staticmethod(images)
    client._execute_with_migration = capture
    atexit.register(archive.close)
    return archive

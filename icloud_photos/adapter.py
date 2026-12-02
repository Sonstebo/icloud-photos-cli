"""The cloud side, behind one small interface.

`Adapter` is what the rest of the package talks to. `ICloudAdapter` is the
real one, a thin layer over pyicloud; tests use a fake with the same shape.
Nothing here writes to iCloud: listing, the change feed and downloads only.
Take care with pyicloud's PhotoAsset: favorite(), unfavorite(), set_favorite()
and delete() are writes, not getters. Read fields with record_field_value.
"""
from __future__ import annotations

import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol, Sequence, TypeVar


class NotLoggedIn(Exception):
    """No usable iCloud session; `photos login` is the fix."""


class CloudError(Exception):
    """iCloud answered with something we cannot use."""


T = TypeVar("T")
RETRY_DELAYS: tuple[float, ...] = (2, 5, 15, 45, 120)
# short: someone is waiting on an opened photo
PHOTOS_SERVICE_DELAYS: tuple[float, ...] = (1, 2, 3, 5, 8)


def retry(fn: Callable[[], T], what: str, delays: Sequence[float] = RETRY_DELAYS,
          sleep: Callable[[float], None] = time.sleep) -> T:
    """Call `fn`, retrying with backoff when the connection drops.

    pyicloud raises several exception types for one reset connection, so any
    failure other than our own CloudError is retried; a long index run must
    not end because Wi-Fi blinked (it did, 2026-09-08, at image 12,165).
    After the last delay the failure becomes a CloudError, which the CLI
    reports as one line; the run is resumable.
    """
    for i, delay in enumerate((*delays, None)):
        try:
            return fn()
        except CloudError:
            raise
        except Exception as err:  # noqa: BLE001 - see above
            if delay is None:
                raise CloudError(f"{what}: iCloud unreachable after {len(delays) + 1} attempts: {err}") from err
            print(f"  {what} failed ({type(err).__name__}), attempt {i + 1}; retrying in {delay:g}s", file=sys.stderr)
            sleep(delay)
    raise AssertionError("unreachable")


@dataclass
class AssetInfo:
    """One photo or video as the catalogue records it.

    `versions` maps a size name (thumb, medium, original, ...) to what is
    known about that rendition: bytes, width, height, type, filename. URLs
    are deliberately not kept: they are signed and short-lived.
    """

    id: str
    master_id: str
    filename: str
    kind: str                      # image | movie
    live: bool
    taken: datetime | None         # capture time, UTC
    added: datetime | None         # when it entered the library, UTC
    width: int | None
    height: int | None
    bytes: int | None              # original size
    favorite: bool
    caption: str | None
    latitude: float | None
    longitude: float | None
    hidden: bool
    versions: dict[str, dict[str, Any]] = field(default_factory=dict)
    deleted: bool = False           # in Recently Deleted

    def fingerprint(self) -> str:
        """A cheap 'has anything I record changed' value."""
        d = asdict(self)
        d["taken"] = self.taken.isoformat() if self.taken else None
        d["added"] = self.added.isoformat() if self.added else None
        return repr(sorted(d.items()))


@dataclass(frozen=True)
class ZoneInfo:
    """One CloudKit zone. `PrimarySync` is the user's own library; a `SharedSync-...`
    zone is a shared library they take part in."""

    name: str
    owner: str | None = None
    kind: str | None = None

    @property
    def shared(self) -> bool:
        return self.name.startswith("SharedSync")


@dataclass
class AlbumInfo:
    id: str
    name: str
    fullname: str


@dataclass
class RawRecord:
    """One CloudKit record as the zone hands it over: type, fields and all.

    `fields` is the record's JSON dump (pyicloud's CKRecord.model_dump) so the
    catalogue can keep it and the adapter can rebuild a PhotoAsset from it.
    A tombstone has deleted=True and no fields.
    """

    name: str
    type: str | None
    deleted: bool
    modified: datetime | None
    fields: dict[str, Any] = field(default_factory=dict)

    @property
    def master_ref(self) -> str | None:
        ref = (self.fields.get("fields") or {}).get("masterRef", {}).get("value") or {}
        return ref.get("recordName") if isinstance(ref, dict) else None

    def value(self, key: str) -> Any:
        f = (self.fields.get("fields") or {}).get(key)
        return f.get("value") if isinstance(f, dict) else None


class Adapter(Protocol):
    def auth_status(self) -> dict[str, Any]: ...
    def zones(self) -> list["ZoneInfo"]: ...
    def iter_zone(self, since: str | None, zone: "ZoneInfo | None" = None
                  ) -> Iterator[tuple[list[RawRecord], str | None]]:
        """Pages of zone changes after `since` (None = from the beginning), each with the token after it."""
        ...
    def asset_from_records(self, asset: RawRecord, master: RawRecord) -> AssetInfo: ...
    def download(self, asset_id: str, version: str, master_id: str | None = None,
                 zone: str | None = None) -> bytes | None: ...
    def download_many(self, items: list[tuple[str, str]], version: str, threads: int = 4,
                      zone: str | None = None) -> Iterator[tuple[str, bytes | None]]:
        """(asset_id, master_id) pairs -> (asset_id, bytes); one lookup per batch, downloads in parallel."""
        ...
    def download_face_crops(self, crop_ids: list[str], threads: int = 4) -> Iterator[tuple[str, bytes | None]]: ...
    def albums(self) -> list[AlbumInfo]: ...


# --- the real one -----------------------------------------------------------

def _utc(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return None


class ICloudAdapter:
    """pyicloud, with the session persisted under our state directory.

    Login itself is delegated to pyicloud's own CLI (`icloud auth login`),
    which handles the keyring, two-factor prompts and session trust. This
    class only ever reopens the session that login left behind.
    """

    def __init__(self, session_dir: Path, username: str = "") -> None:
        self.session_dir = Path(session_dir)
        self.username = username
        self._api: Any = None
        self._photos: Any = None

    # pyicloud is imported lazily so `photos --help` and offline commands
    # start fast and tests never touch it
    def _state(self) -> Any:
        from pyicloud.cli.context import CLIState, LogLevel, OutputFormat

        return CLIState(
            username=self.username or None,
            password=None,
            china_mainland=None,
            interactive=False,
            accept_terms=False,
            with_family=False,
            session_dir=str(self.session_dir),
            http_proxy=None,
            https_proxy=None,
            no_verify_ssl=False,
            log_level=LogLevel.ERROR,
            output_format=OutputFormat.JSON,
        )

    def api(self) -> Any:
        if self._api is None:
            from pyicloud.cli.context import CLIAbort

            try:
                self._api = self._state().get_api()
            except CLIAbort as err:
                # pyicloud's message ends with its own login instructions; ours differ
                raise NotLoggedIn(str(err).split(" To log in")[0].rstrip(".")) from err
        return self._api

    def photos(self) -> Any:
        # After a new login Apple re-indexes the library for the session and, for a while,
        # answers about every other request with "not finished indexing" (seen 2026-10-11:
        # failed, ok, failed seconds apart). A fetch-on-open is asked once per photo, so a
        # short retry here is what makes it succeed instead of the app showing an error.
        # Each attempt opens the session afresh: retried on one session object the answer
        # stayed "not finished indexing" six times running while new processes got through.
        if self._photos is None:
            self.api()   # outside the retry: not being logged in is not transient

            def attempt() -> Any:
                self._api = None
                return self.api().photos

            self._photos = retry(attempt, "photos service", PHOTOS_SERVICE_DELAYS)
        return self._photos

    def auth_status(self) -> dict[str, Any]:
        try:
            api = self.api()
        except NotLoggedIn as err:
            return {"authenticated": False, "reason": str(err)}
        status = dict(api.get_auth_status())
        status["username"] = getattr(api, "apple_id", None) or getattr(api, "_apple_id", None)
        return status

    def _library(self) -> Any:
        return self.photos().libraries["root"]

    def zones(self) -> list[ZoneInfo]:
        """Every zone the account can read, the user's own library first.

        A shared library is a second zone. Its photos are not in `PrimarySync` at
        all, so a library that ignores it is simply missing them.
        """
        library = self._library()
        own = ZoneInfo(**{k: v for k, v in
                          (("name", library.zone_id.get("zoneName")),
                           ("owner", library.zone_id.get("ownerRecordName")),
                           ("kind", library.zone_id.get("zoneType"))) if v is not None})
        found = [own]
        try:
            listed = library._client.zones_list().zones or []
        except Exception as err:  # noqa: BLE001
            raise CloudError(f"could not list the account's zones: {err}") from err
        for z in listed:
            zid = getattr(z, "zoneID", z)
            name = getattr(zid, "zoneName", None)
            if not name or name == own.name:
                continue
            found.append(ZoneInfo(name, getattr(zid, "ownerRecordName", None),
                                  getattr(zid, "zoneType", None)))
        return found

    def _zone_id(self, zone: ZoneInfo | str | None) -> dict[str, Any]:
        library = self._library()
        if zone is None:
            return dict(library.zone_id)
        name = zone if isinstance(zone, str) else zone.name
        if name == library.zone_id.get("zoneName"):
            return dict(library.zone_id)
        for z in self.zones():
            if z.name == name:
                out = {"zoneName": z.name}
                if z.owner:
                    out["ownerRecordName"] = z.owner
                if z.kind:
                    out["zoneType"] = z.kind
                return out
        raise CloudError(f"no zone named {name!r} on this account")

    def iter_zone(self, since: str | None, zone: ZoneInfo | None = None
                  ) -> Iterator[tuple[list[RawRecord], str | None]]:
        from pyicloud.common.cloudkit import CKRecord, CKZoneChangesZoneReq, CKZoneID

        library = self._library()
        zone_req = CKZoneChangesZoneReq(zoneID=CKZoneID(**self._zone_id(zone)),
                                        syncToken=since, reverse=False)
        for zone in library._client.iter_changes(zone_req=zone_req):
            page = []
            for rec in zone.records:
                if isinstance(rec, CKRecord):
                    page.append(RawRecord(rec.recordName, rec.recordType, bool(rec.deleted),
                                          rec.modified.timestamp if rec.modified else None,
                                          rec.model_dump(mode="json")))
                else:
                    page.append(RawRecord(rec.recordName, None, True, None))
            yield page, zone.syncToken

    def asset_from_records(self, asset: RawRecord, master: RawRecord) -> AssetInfo:
        from pyicloud.common.cloudkit import CKRecord

        library = self._library()
        photo = library.asset_type(self.photos(), CKRecord.model_validate(master.fields),
                                   CKRecord.model_validate(asset.fields), library=library)
        return self._info(photo)

    def download(self, asset_id: str, version: str, master_id: str | None = None,
                 zone: str | None = None) -> bytes | None:
        """Fetch fresh records by name (download URLs in stored records expire) and download.

        Not PhotoAlbum.get(): when its index lookup misses, pyicloud walks the
        whole library looking for the id, which is minutes per photo here.
        """
        from pyicloud.common.cloudkit import CKRecord, CKZoneIDReq

        library = self._library()
        names = [asset_id] + ([master_id] if master_id else [])
        zone_id = CKZoneIDReq(**self._zone_id(zone))
        found = {r.recordName: r for r in library._client.lookup(record_names=names, zone_id=zone_id).records
                 if isinstance(r, CKRecord)}
        asset = found.get(asset_id)
        if asset is None:
            return None
        if master_id is None:
            ref = RawRecord(asset_id, "CPLAsset", False, None, asset.model_dump(mode="json")).master_ref
            if not ref:
                return None
            more = library._client.lookup(record_names=[ref], zone_id=zone_id).records
            found.update({r.recordName: r for r in more if isinstance(r, CKRecord)})
            master_id = ref
        master = found.get(master_id)
        if master is None:
            return None
        photo = library.asset_type(self.photos(), master, asset, library=library)
        return photo.download(version)

    def download_many(self, items: list[tuple[str, str]], version: str, threads: int = 4,
                      zone: str | None = None) -> Iterator[tuple[str, bytes | None]]:
        from concurrent.futures import ThreadPoolExecutor

        from pyicloud.common.cloudkit import CKRecord, CKZoneIDReq

        library = self._library()
        zone_id = CKZoneIDReq(**self._zone_id(zone))
        client = library._client

        def fetch(photo: Any) -> bytes | None:
            url = photo.download_url(version)
            return retry(lambda: client.download_asset_bytes(url), "download") if url else None

        for i in range(0, len(items), 50):
            batch = items[i:i + 50]
            names = [n for pair in batch for n in pair]
            found = {r.recordName: r for r in retry(lambda: client.lookup(record_names=names, zone_id=zone_id), "record lookup").records
                     if isinstance(r, CKRecord)}
            photos = []
            for asset_id, master_id in batch:
                asset, master = found.get(asset_id), found.get(master_id)
                photos.append((asset_id, library.asset_type(self.photos(), master, asset, library=library)
                               if asset is not None and master is not None else None))
            with ThreadPoolExecutor(max_workers=threads) as pool:
                futures = [(asset_id, pool.submit(fetch, p) if p is not None else None) for asset_id, p in photos]
                for asset_id, fut in futures:
                    try:
                        yield asset_id, (fut.result() if fut is not None else None)
                    except Exception:  # noqa: BLE001 - one bad download must not end the run
                        yield asset_id, None

    def download_face_crops(self, crop_ids: list[str], threads: int = 4) -> Iterator[tuple[str, bytes | None]]:
        from concurrent.futures import ThreadPoolExecutor

        from pyicloud.common.cloudkit import CKRecord, CKZoneIDReq

        library = self._library()
        # People and their reference crops belong to the user's own library; a
        # shared zone carries photographs and nothing else.
        zone_id = CKZoneIDReq(**self._zone_id(None))
        client = library._client

        def url_of(rec: Any) -> str | None:
            res = (rec.model_dump(mode="json").get("fields") or {}).get("resFaceCropRes", {}).get("value") or {}
            return res.get("downloadURL")

        for i in range(0, len(crop_ids), 50):
            batch = crop_ids[i:i + 50]
            found = {r.recordName: r for r in retry(lambda: client.lookup(record_names=batch, zone_id=zone_id), "record lookup").records
                     if isinstance(r, CKRecord)}
            urls = {cid: url_of(found[cid]) for cid in batch if cid in found}
            with ThreadPoolExecutor(max_workers=threads) as pool:
                futures = {cid: pool.submit(client.download_asset_bytes, url) for cid, url in urls.items() if url}
                for cid in batch:
                    fut = futures.get(cid)
                    try:
                        yield cid, (fut.result() if fut is not None else None)
                    except Exception:  # noqa: BLE001
                        yield cid, None

    def albums(self) -> list[AlbumInfo]:
        return [AlbumInfo(a.id, a.name, a.fullname) for a in self.photos().albums]

    @staticmethod
    def _info(photo: Any) -> AssetInfo:
        from pyicloud.services.photos_cloudkit.mappers import decode_encrypted_text, record_field_value
        from pyicloud.services.photos_cloudkit.materialize import _extract_location

        asset_record = photo.asset_record
        width, height = photo.dimensions
        location = _extract_location(asset_record)
        versions = {}
        for key, res in photo.versions.items():
            versions[key] = {
                "bytes": res.get("size"),
                "width": res.get("width"),
                "height": res.get("height"),
                "type": res.get("type"),
                "filename": res.get("filename"),
            }
        return AssetInfo(
            id=photo.id,
            master_id=photo.master_id,
            filename=photo.filename,
            kind=photo.item_type,
            live=bool(photo.is_live_photo),
            taken=_utc(photo.asset_date),
            added=_utc(photo.added_date),
            width=width,
            height=height,
            bytes=photo.size,
            # read the field: PhotoAsset.favorite() is a *setter* in pyicloud 2.7
            # (it marks the asset as a favourite in iCloud), as are unfavorite(),
            # set_favorite(), delete() and PhotoAlbum.add_photo(). Never call them.
            favorite=bool(record_field_value(asset_record, "isFavorite") or 0),
            caption=decode_encrypted_text(asset_record, "captionEnc") or None,
            latitude=location.get("latitude"),
            longitude=location.get("longitude"),
            hidden=bool(record_field_value(asset_record, "isHidden") or 0),
            deleted=bool(record_field_value(asset_record, "isDeleted") or 0),
            versions=versions,
        )

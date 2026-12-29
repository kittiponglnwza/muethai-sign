import type { StudioClipRecord } from './datasetStudio';

const DB_NAME = 'MueThaiStudioDB';
const DB_VERSION = 1;
const STORE_CLIPS = 'clips';

export interface StudioClipPersistence {
  loadAll(): Promise<StudioClipRecord[]>;
  put(clip: StudioClipRecord): Promise<void>;
  remove(clipId: string): Promise<void>;
  clear(): Promise<void>;
}

function sortClipsNewestFirst(clips: StudioClipRecord[]): StudioClipRecord[] {
  return [...clips].sort((a, b) =>
    (b.recorded_at_iso ?? '').localeCompare(a.recorded_at_iso ?? ''),
  );
}

/**
 * In-memory fallback used in headless tests or browsers where IndexedDB is disabled.
 */
export class InMemoryStudioStorage implements StudioClipPersistence {
  private readonly store = new Map<string, StudioClipRecord>();

  async loadAll(): Promise<StudioClipRecord[]> {
    return sortClipsNewestFirst(Array.from(this.store.values()));
  }

  async put(clip: StudioClipRecord): Promise<void> {
    this.store.set(clip.clip_id, clip);
  }

  async remove(clipId: string): Promise<void> {
    this.store.delete(clipId);
  }

  async clear(): Promise<void> {
    this.store.clear();
  }
}

/**
 * Local-only IndexedDB persistence for Dataset Studio clips so recordings survive
 * page reloads and iPad Safari memory eviction without ever leaving the device.
 */
export class IndexedDbStudioStorage implements StudioClipPersistence {
  private readonly idbFactory: IDBFactory | undefined;
  private dbPromise: Promise<IDBDatabase | null> | null = null;

  constructor(
    idbFactory: IDBFactory | undefined = typeof globalThis !== 'undefined'
      ? (globalThis as { indexedDB?: IDBFactory }).indexedDB
      : undefined,
  ) {
    this.idbFactory = idbFactory;
  }

  private openDb(): Promise<IDBDatabase | null> {
    if (!this.idbFactory) return Promise.resolve(null);
    if (this.dbPromise) return this.dbPromise;

    this.dbPromise = new Promise<IDBDatabase | null>((resolve) => {
      try {
        const req = this.idbFactory!.open(DB_NAME, DB_VERSION);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(STORE_CLIPS)) {
            db.createObjectStore(STORE_CLIPS, { keyPath: 'clip_id' });
          }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => {
          this.dbPromise = null;
          resolve(null);
        };
      } catch {
        this.dbPromise = null;
        resolve(null);
      }
    });
    return this.dbPromise;
  }

  async loadAll(): Promise<StudioClipRecord[]> {
    const db = await this.openDb();
    if (!db) return [];
    return new Promise<StudioClipRecord[]>((resolve) => {
      try {
        const tx = db.transaction(STORE_CLIPS, 'readonly');
        const req = tx.objectStore(STORE_CLIPS).getAll();
        req.onsuccess = () => {
          const rows = Array.isArray(req.result) ? (req.result as StudioClipRecord[]) : [];
          resolve(sortClipsNewestFirst(rows));
        };
        req.onerror = () => resolve([]);
      } catch {
        resolve([]);
      }
    });
  }

  async put(clip: StudioClipRecord): Promise<void> {
    const db = await this.openDb();
    if (!db) return;
    await new Promise<void>((resolve) => {
      try {
        const tx = db.transaction(STORE_CLIPS, 'readwrite');
        tx.objectStore(STORE_CLIPS).put(clip);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
        tx.onabort = () => resolve();
      } catch {
        resolve();
      }
    });
  }

  async remove(clipId: string): Promise<void> {
    const db = await this.openDb();
    if (!db) return;
    await new Promise<void>((resolve) => {
      try {
        const tx = db.transaction(STORE_CLIPS, 'readwrite');
        tx.objectStore(STORE_CLIPS).delete(clipId);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
        tx.onabort = () => resolve();
      } catch {
        resolve();
      }
    });
  }

  async clear(): Promise<void> {
    const db = await this.openDb();
    if (!db) return;
    await new Promise<void>((resolve) => {
      try {
        const tx = db.transaction(STORE_CLIPS, 'readwrite');
        tx.objectStore(STORE_CLIPS).clear();
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
        tx.onabort = () => resolve();
      } catch {
        resolve();
      }
    });
  }
}

export function createStudioStorage(
  idbFactory: IDBFactory | undefined = typeof globalThis !== 'undefined'
    ? (globalThis as { indexedDB?: IDBFactory }).indexedDB
    : undefined,
): StudioClipPersistence {
  return idbFactory ? new IndexedDbStudioStorage(idbFactory) : new InMemoryStudioStorage();
}

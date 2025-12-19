import asyncio
import sys
import os

# Ensure src is importable
sys.path.append(os.getcwd())

from src.data_engine import DataManager, CryptoStreamer, StockFetcher

async def main():
    print("Initializing Data Manager...")
    manager = DataManager()
    
    print("izing Streamers...")
    crypto = CryptoStreamer(manager)
    stock = StockFetcher(manager)
    
    # Start tasks
    t1 = asyncio.create_task(crypto.start_stream())
    t2 = asyncio.create_task(stock.start_loop())
    
    print("Streamers started. Monitoring data for 10 seconds...")
    
    for i in range(10):
        await asyncio.sleep(1)
        snapshot = await manager.get_snapshot()
        print(f"[{i}s] Crypto Count: {len(snapshot['crypto'])} | Stocks Count: {len(snapshot['stocks'])}")
        if snapshot['crypto']:
             print("Sample Crypto:", list(snapshot['crypto'].items())[0])
        if snapshot['stocks']:
             print("Sample Stock:", list(snapshot['stocks'].items())[0])
             
    print("Stopping streamers...")
    crypto.stop()
    stock.stop()
    
    # Give time to cleanup
    await asyncio.sleep(1)
    print("Done.")

if __name__ == "__main__":
    # Windows specific event loop policy fix for some versions/libraries
    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        
    asyncio.run(main())

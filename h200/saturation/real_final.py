"""Importing this entry point in a clean data worker must perform no CUDA work."""
if __name__ == "__main__":
    from real_final_driver import main
    main()
